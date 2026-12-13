"""Train ordinary LoRA in FP32 on CPU. Run from any directory; outputs must be new."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from autograd import value_and_grad
from safetensors.numpy import load_file
from threadpoolctl import threadpool_limits

from input_data import sha256
from lora_model import StoriesModel, initial_weights, save_adapter

ROOT = Path(__file__).resolve().parent


def train(base_file, out, cfg):
    if sha256(base_file) != cfg["base_sha256"]:
        raise ValueError("Unexpected base checkpoint SHA-256")
    blocks = np.load(ROOT / "inputs/train_ids.npy")
    order = np.load(ROOT / "inputs/epoch_order.npy")
    batch = cfg["batch_size"]
    assert blocks.shape == (cfg["train_examples"], cfg["targets_per_example"] + 1)
    assert np.all((blocks >= 0) & (blocks < cfg["vocab_size"]))
    assert len(blocks) % batch == 0
    assert order.shape == (cfg["epochs"], len(blocks))
    assert np.all(np.sort(order, axis=1) == np.arange(len(blocks)))
    out.mkdir(parents=True, exist_ok=False)
    model = StoriesModel(base_file, cfg)
    weights = initial_weights(cfg)
    save_adapter(out / "initial_adapter", weights, cfg)
    m = {k: np.zeros_like(v) for k, v in weights.items()}
    v = {k: np.zeros_like(a) for k, a in weights.items()}
    loss_and_grad = value_and_grad(model.loss)
    beta1, beta2 = cfg["betas"]
    step = 0

    def full_train_loss():
        values = [model.loss(weights, blocks[i:i + batch]) for i in range(0, len(blocks), batch)]
        return float(np.mean(values, dtype="float64"))

    with (out / "train_loss.csv").open("w", newline="") as history, (out / "epoch_loss.csv").open("w", newline="") as epochs:
        trace = csv.writer(history)
        trace.writerow(["step", "epoch", "target_tokens", "batch_loss_before_update"])
        curve = csv.writer(epochs)
        curve.writerow(["step", "epochs_completed", "full_train_loss"])
        def checkpoint(epoch):
            loss = full_train_loss()
            curve.writerow([step, epoch, loss])
            epochs.flush()
            print(f"epoch={epoch} step={step} full_train_loss={loss:.6f}", flush=True)
            return loss

        start = checkpoint(0)
        for epoch, indices in enumerate(order, 1):
            for i in range(0, len(indices), batch):
                data = blocks[indices[i:i + batch]]
                loss, grads = loss_and_grad(weights, data)
                if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in grads.values()):
                    raise FloatingPointError("Non-finite training loss or gradient")
                step += 1
                for name, g in grads.items():
                    m[name] = beta1 * m[name] + (1 - beta1) * g
                    v[name] = beta2 * v[name] + (1 - beta2) * g * g
                    corrected_m = m[name] / (1 - beta1 ** step)
                    corrected_v = v[name] / (1 - beta2 ** step)
                    weights[name] -= cfg["learning_rate"] * corrected_m / (np.sqrt(corrected_v) + cfg["epsilon"])
                trace.writerow([step, epoch, batch * cfg["targets_per_example"], float(loss)])
                history.flush()
                if step % 16 == 0:
                    print(f"step={step} batch_loss={loss:.5f}", flush=True)
            end = checkpoint(epoch)

    save_adapter(out / "adapter", weights, cfg)
    reloaded = load_file(str(out / "adapter/adapter_model.safetensors"))
    before = model.logits(weights, blocks[:1, :12])
    after = model.logits(reloaded, blocks[:1, :12])
    assert np.array_equal(before, after)
    result = {"device": "CPU", "precision": "float32", "optimizer": "Adam", "base_parameters": sum(a.size for a in model.base.values()),
              "trainable_parameters": sum(a.size for a in weights.values()), "steps": step,
              "train_examples": len(blocks), "target_tokens_per_epoch": int(blocks[:, 1:].size),
              "initial_full_train_loss": start, "final_full_train_loss": end,
              "base_sha256_before_and_after": sha256(base_file),
              "adapter_sha256": sha256(out / "adapter/adapter_model.safetensors"),
              "reloaded_max_abs_logit_difference": float(np.max(np.abs(before - after)))}
    assert result["base_sha256_before_and_after"] == cfg["base_sha256"]
    (out / "run.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-file", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    with threadpool_limits(limits=args.threads):
        train(args.base_file, args.output, json.loads((ROOT / "config.json").read_text()))
