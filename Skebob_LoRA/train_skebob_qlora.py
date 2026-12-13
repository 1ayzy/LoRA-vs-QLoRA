"""Train Skebob's Stories15M adapter. Both GPU modes use the original LoRA inputs."""
import argparse
import csv
import importlib.metadata as metadata
import json
from io import StringIO
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from peft.utils import get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from input_data import sha256

ROOT = Path(__file__).resolve().parent


def load_adapter(folder, device, dtype, trainable=False, nf4=False):
    cfg = json.loads((ROOT / "config.json").read_text())
    if sha256(ROOT / "base/model.safetensors") != cfg["base_sha256"]:
        raise ValueError("Unexpected base checkpoint")
    options = dict(torch_dtype=dtype, attn_implementation="eager", local_files_only=True)
    if nf4:
        from bitsandbytes.nn import Linear4bit

        options["device_map"] = {"": 0}
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["lm_head"],
        )
    # The checkpoint stores the shared matrix as lm_head.weight.
    # Transformers 4 ties the output head to the input embeddings.
    from tempfile import TemporaryDirectory
    from safetensors.torch import save_file

    with TemporaryDirectory() as temporary:
        fixed = Path(temporary)
        (fixed / "config.json").write_bytes((ROOT / "base/config.json").read_bytes())
        weights = load_file(str(ROOT / "base/model.safetensors"))
        if "model.embed_tokens.weight" not in weights:
            weights["model.embed_tokens.weight"] = weights.pop("lm_head.weight")
        save_file(weights, str(fixed / "model.safetensors"), metadata={"format": "pt"})
        del weights
        base = AutoModelForCausalLM.from_pretrained(str(fixed), **options)
    embeddings = base.get_input_embeddings().weight
    if embeddings.is_meta or base.get_output_embeddings().weight is not embeddings:
        raise RuntimeError("The shared input/output weights did not load correctly")
    if nf4:
        quantized = [m for m in base.modules() if isinstance(m, Linear4bit)]
        if not quantized or any(
            m.weight.device.type != "cuda" or m.weight.quant_state is None
            or m.weight.quant_state.quant_type != "nf4"
            or not m.weight.quant_state.nested for m in quantized
        ):
            raise RuntimeError("Expected CUDA linear layers with NF4 and double quantization")
    else:
        base.to(device)
    base.config.use_cache = False
    # The shared loop doesn't use gradient checkpointing. Freeze explicitly so
    # the non-quantized base tensors keep the same dtype in both GPU branches.
    base.requires_grad_(False)
    model = PeftModel.from_pretrained(
        base, str(folder), is_trainable=trainable, autocast_adapter_dtype=True,
    )
    if trainable:
        enabled = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
        if len(enabled) != 24 or any(".lora_" not in k for k, _ in enabled):
            raise RuntimeError("Only the 24 LoRA tensors may be trainable")
        if sum(p.numel() for _, p in enabled) != 55296:
            raise RuntimeError("Unexpected trainable parameter count")
        if any(p.dtype != torch.float32 for _, p in enabled):
            raise RuntimeError("Expected FP32 adapter tensors")
        expected = load_file(str(folder / "adapter_model.safetensors"))
        loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
        if loaded.keys() != expected.keys() or any(
            not torch.equal(loaded[k].detach().cpu(), expected[k]) for k in expected
        ):
            raise RuntimeError("Initial adapter differs from the reference")
    return model


def check_saved_adapter():
    reference = np.load(ROOT / "results/load_check.npz")
    model = load_adapter(ROOT / "adapter", "cpu", torch.float32).eval()
    ids = torch.tensor(reference["input_ids"], dtype=torch.long)[None]
    with torch.inference_mode():
        actual = model(input_ids=ids).logits[0, reference["positions"].tolist()].float().numpy()
    np.testing.assert_allclose(actual, reference["logits"], rtol=2e-5, atol=3e-4)
    print("FP32 adapter verified. Maximum absolute logit difference:", float(np.max(np.abs(actual-reference["logits"]))))


def train_updates(model, blocks, order, cfg, device, mixed, record, max_steps=None):
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
                                 eps=cfg["epsilon"], weight_decay=cfg["weight_decay"], foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed, init_scale=128.)
    batch_size = cfg["batch_size"]
    model.train()
    step = 0
    for epoch, indices in enumerate(order, 1):
        for start in range(0, len(indices), batch_size):
            data = torch.as_tensor(blocks[indices[start:start+batch_size]], dtype=torch.long, device=device)
            for attempt in range(8):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=mixed):
                    logits = model(input_ids=data[:, :-1], use_cache=False).logits
                    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), data[:, 1:].reshape(-1))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss).backward()
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    break
            else:
                raise FloatingPointError("FP16 update repeatedly overflowed")
            step += 1
            record.writerow([step, epoch, data.shape[0] * (data.shape[1]-1), loss.detach().item()])
            if step == max_steps:
                return step
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-adapter", action="store_true", help="Load and validate the supplied trained adapter on CPU")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp32")
    parser.add_argument("--mode", choices=["lora", "qlora"], default="lora")
    parser.add_argument("--max-steps", type=int, help="Short run to check the GPU setup")
    parser.add_argument("--batch-size", type=int, help="Override the configured batch size")
    parser.add_argument("--warmup-steps", type=int, default=0, help="Untimed steps on a separate model")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check_adapter:
        check_saved_adapter()
        return
    if args.output is None:
        parser.error("--output is required for a training run")
    nf4 = args.mode == "qlora"
    if nf4 and (args.device != "cuda" or args.precision != "fp16"):
        parser.error("Use --device cuda --precision fp16 for QLoRA")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; choose --device cpu or run on a GPU")
    mixed = args.precision == "fp16"
    if mixed and args.device != "cuda":
        parser.error("FP16 mode requires CUDA")
    cfg = json.loads((ROOT / "config.json").read_text())
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if cfg["batch_size"] < 1:
        parser.error("--batch-size must be positive")
    paths = {key: ROOT / value for key, value in {
        "config": "config.json",
        "initial_adapter_config": "initial_adapter/adapter_config.json",
        "initial_adapter_weights": "initial_adapter/adapter_model.safetensors",
        "train_ids": "inputs/train_ids.npy",
        "epoch_order": "inputs/epoch_order.npy",
    }.items()}
    blocks = np.load(paths["train_ids"], allow_pickle=False)
    order = np.load(paths["epoch_order"], allow_pickle=False)
    n = cfg["train_examples"]
    if blocks.shape != (n, cfg["targets_per_example"] + 1) or order.shape != (cfg["epochs"], n):
        raise ValueError("Unexpected input data or batch order shape")
    if blocks.dtype.kind not in "iu" or order.dtype.kind not in "iu":
        raise ValueError("Training tokens and order must be integers")
    if not np.all(blocks[:, 0] == cfg["bos_token_id"]) or np.any(blocks < 0) or np.any(blocks >= cfg["vocab_size"]):
        raise ValueError("Invalid training token IDs")
    if any(not np.array_equal(np.sort(row), np.arange(n)) for row in order):
        raise ValueError("Invalid order: each epoch must visit every training block once")
    if n % cfg["batch_size"] or cfg["gradient_accumulation"] != 1:
        raise ValueError("Expected complete batches and no gradient accumulation")
    full_steps = len(order) * n // cfg["batch_size"]
    if not 0 <= args.warmup_steps < full_steps:
        parser.error(f"--warmup-steps must be in [0, {full_steps - 1}]")
    if args.max_steps is not None and not 1 <= args.max_steps < full_steps:
        parser.error(f"--max-steps must be in [1, {full_steps - 1}]; omit for the full run")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    cuda = args.device == "cuda"
    dtype = torch.float16 if mixed else torch.float32
    if args.warmup_steps:
        warmup = load_adapter(ROOT / "initial_adapter", args.device, dtype, trainable=True, nf4=nf4)
        train_updates(warmup, blocks, order, cfg, args.device, mixed,
                      csv.writer(StringIO()), args.warmup_steps)
        if cuda:
            torch.cuda.synchronize()
        del warmup
        torch.manual_seed(cfg["seed"])
    trained = load_adapter(ROOT / "initial_adapter", args.device, dtype, trainable=True, nf4=nf4)
    cuda_info = {}
    mib = 1024 ** 2
    with (args.output / "train_loss.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "epoch", "target_tokens", "batch_loss_before_update"])
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start_memory = torch.cuda.memory_allocated()
        start = perf_counter()
        steps = train_updates(trained, blocks, order, cfg, args.device, mixed, writer, args.max_steps)
        if cuda:
            torch.cuda.synchronize()
        seconds = perf_counter() - start
        if cuda:
            cuda_info = {
                "gpu": torch.cuda.get_device_name(),
                "cuda_version": torch.version.cuda,
                "pre_training_allocated_mib": start_memory / mib,
                "peak_vram_mib": torch.cuda.max_memory_allocated() / mib,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / mib,
            }
    adapter_dir = args.output / "adapter"
    trained.peft_config["default"].base_model_name_or_path = cfg["base_model"]
    trained.peft_config["default"].revision = cfg["base_revision"]
    trained.save_pretrained(str(adapter_dir), safe_serialization=True, save_embedding_layers=False)
    initial = load_file(str(paths["initial_adapter_weights"]))
    saved = load_file(str(adapter_dir / "adapter_model.safetensors"))
    if saved.keys() != initial.keys() or not all(torch.isfinite(v).all() for v in saved.values()):
        raise RuntimeError("Saved adapter is invalid")
    if all(torch.equal(saved[k], initial[k]) for k in initial):
        raise RuntimeError("The saved adapter did not update")
    packages = ["torch", "transformers", "peft", "accelerate", "numpy", "safetensors"]
    if nf4:
        packages.append("bitsandbytes")
    info = {
        "method": args.mode,
        "run_type": "full" if args.max_steps is None else "smoke",
        "base_model": cfg["base_model"],
        "base_revision": cfg["base_revision"],
        "base_sha256": cfg["base_sha256"],
        "dataset": cfg["dataset"],
        "dataset_config": cfg["dataset_config"],
        "dataset_revision": cfg["dataset_revision"],
        "input_sha256": {k: sha256(v) for k, v in paths.items()},
        "adapter_sha256": sha256(adapter_dir / "adapter_model.safetensors"),
        "device": args.device,
        "base_precision": "4-bit NF4" if nf4 else args.precision,
        "model_compute_precision": args.precision,
        "trainable_precision": "float32",
        "double_quantization": nf4,
        "optimizer": "Adam",
        "trainable_parameters": sum(p.numel() for p in trained.parameters() if p.requires_grad),
        "steps": steps,
        "batch_size": cfg["batch_size"],
        "warmup_steps": args.warmup_steps,
        "training_seconds": seconds,
        "versions": {name: metadata.version(name) for name in packages},
        **cuda_info,
    }
    (args.output / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
