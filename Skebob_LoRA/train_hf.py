"""Re-run the same LoRA updates in Hugging Face / PyTorch. Inputs and initial A/B are fixed."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

from input_data import sha256

ROOT = Path(__file__).resolve().parent


def load_adapter(folder, device, dtype, trainable=False):
    cfg = json.loads((ROOT / "config.json").read_text())
    if sha256(ROOT / "base/model.safetensors") != cfg["base_sha256"]:
        raise ValueError("Unexpected base checkpoint")
    base = AutoModelForCausalLM.from_pretrained(
        str(ROOT / "base"), torch_dtype=dtype, attn_implementation="eager",
        local_files_only=True,
    ).to(device)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(folder), is_trainable=trainable)
    if trainable:
        enabled = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
        if len(enabled) != 24 or any(".lora_" not in k for k, _ in enabled):
            raise RuntimeError("Only the 24 LoRA tensors may be trainable")
        if sum(p.numel() for _, p in enabled) != 55296:
            raise RuntimeError("Unexpected trainable parameter count")
    return model


def check_saved_adapter():
    reference = np.load(ROOT / "results/load_check.npz")
    model = load_adapter(ROOT / "adapter", "cpu", torch.float32).eval()
    ids = torch.tensor(reference["input_ids"], dtype=torch.long)[None]
    with torch.inference_mode():
        actual = model(input_ids=ids).logits[0, reference["positions"].tolist()].float().numpy()
    np.testing.assert_allclose(actual, reference["logits"], rtol=2e-5, atol=3e-4)
    print("FP32 adapter verified. Maximum absolute logit difference:", float(np.max(np.abs(actual-reference["logits"]))))


def train_updates(model, blocks, order, cfg, device, mixed, record):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-adapter", action="store_true", help="Load and validate the supplied trained adapter on CPU")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp32")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check_adapter:
        check_saved_adapter()
        return
    if args.output is None:
        parser.error("--output is required for a training run")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; choose --device cpu or run on a GPU")
    mixed = args.precision == "fp16"
    if mixed and args.device != "cuda":
        parser.error("FP16 mode requires CUDA")
    cfg = json.loads((ROOT / "config.json").read_text())
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    trained = load_adapter(ROOT / "initial_adapter", args.device, torch.float16 if mixed else torch.float32, trainable=True)
    blocks = np.load(ROOT / "inputs/train_ids.npy")
    order = np.load(ROOT / "inputs/epoch_order.npy")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "train_loss.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "epoch", "target_tokens", "batch_loss_before_update"])
        train_updates(trained, blocks, order, cfg, args.device, mixed, writer)
    trained.save_pretrained(str(args.output / "adapter"), safe_serialization=True, save_embedding_layers=False)
    info = {"base_model": cfg["base_model"], "base_revision": cfg["base_revision"],
            "device": args.device, "base_precision": args.precision, "trainable_precision": "float32",
            "steps": len(order)*len(blocks)//cfg["batch_size"]}
    (args.output / "run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
