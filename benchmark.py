import csv
import json
import os
import random
import subprocess
import sys
from itertools import count
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from safetensors import safe_open


ROOT = Path(__file__).resolve().parent
METRICS = ["training_seconds", "tokens_per_second", "peak_vram_mib", "peak_reserved_mib",
           "pre_training_allocated_mib"]


def result_folder(prefix):
    parent = ROOT / "results"
    parent.mkdir(exist_ok=True)
    numbers = [int(path.stem.removeprefix(prefix)) for folder in (parent, ROOT)
               for path in folder.glob(prefix + "*") if path.stem.removeprefix(prefix).isdecimal()]
    for number in count(max(numbers, default=0) + 1):
        try:
            path = parent / f"{prefix}{number}"
            path.mkdir()
            return path
        except FileExistsError:
            continue


def model_info(experiment, config, sizes, repeats, warmup, kind):
    with safe_open(str(experiment / "base/model.safetensors"), framework="numpy") as weights:
        parameters = sum(prod(weights.get_slice(key).get_shape()) for key in weights.keys())
    settings = config.copy()
    settings.pop("batch_size")
    settings["optimizer_warmup_steps"] = settings.pop("warmup_steps")
    return {
        "benchmark": kind, "batch_sizes": sizes, "repeats": repeats, "warmup_steps": warmup,
        "architecture": json.loads((experiment / "base/config.json").read_text())["architectures"][0],
        "base_parameters": parameters, "configuration": settings, "methods": {},
    }


def collect_run(metadata, info, history, repeat, size, method):
    config = metadata["configuration"]
    smoke = metadata["benchmark"] == "benchmark_smoke"
    steps = 2 if smoke else config["epochs"] * config["train_examples"] // size
    per_step = size * config["targets_per_example"]
    if (info["method"] != method or info["steps"] != steps or info.get("batch_size", size) != size
            or info.get("warmup_steps", 0) != metadata["warmup_steps"]
            or info["run_type"] != ("smoke" if smoke else "full")
            or info["base_sha256"] != config["base_sha256"]):
        raise ValueError("Параметры запуска отличаются от протокола")
    if len(history) != steps or any(int(row["step"]) != i or int(row["target_tokens"]) != per_step
                                    for i, row in enumerate(history, 1)):
        raise ValueError("Неполная история обучения")

    for key in ("gpu", "cuda_version", "input_sha256", "optimizer", "trainable_parameters",
                "model_compute_precision", "trainable_precision"):
        if metadata.setdefault(key, info[key]) != info[key]:
            raise ValueError(f"Внутри серии изменился параметр {key}")
    precision = {key: info[key] for key in ("base_precision", "double_quantization", "versions")}
    if metadata["methods"].setdefault(method, precision) != precision:
        raise ValueError(f"Изменилась конфигурация {method}")

    tokens = steps * per_step
    return {
        "repeat": repeat, "batch_size": size, "method": method, "steps": steps, "target_tokens": tokens,
        "training_seconds": info["training_seconds"], "tokens_per_second": tokens / info["training_seconds"],
        "peak_vram_mib": info["peak_vram_mib"], "peak_reserved_mib": info["peak_reserved_mib"],
        "pre_training_allocated_mib": info["pre_training_allocated_mib"], "adapter_sha256": info["adapter_sha256"],
    }


def save_results(folder, metadata, runs, history):
    measurements = pd.DataFrame(runs)
    grouped = measurements.groupby(["batch_size", "method"])
    summary = grouped[METRICS].mean()
    summary.insert(0, "runs", grouped.size())
    summary.insert(2, "median_seconds", grouped.training_seconds.median())
    summary.insert(3, "sd_seconds", grouped.training_seconds.std())
    summary.to_csv(folder / "summary.csv")
    pd.DataFrame(history).to_csv(folder / "train_loss.csv", index=False)
    measurements.to_csv(folder / "runs.csv", index=False)
    (folder / "model.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def benchmark(experiment, kind, repeats, sizes=None, warmup=0):
    experiment = experiment.resolve()
    config = json.loads((experiment / "config.json").read_text())
    sizes = sorted(set(sizes or [config["batch_size"]]))
    if any(size < 1 or config["train_examples"] % size for size in sizes):
        raise SystemExit("Размер батча должен быть положительным делителем числа примеров.")
    if repeats < 1 or not 0 <= warmup < config["epochs"] * config["train_examples"] // max(sizes):
        raise SystemExit("Проверьте число повторений и шагов прогрева.")

    metadata = model_info(experiment, config, sizes, repeats, warmup, kind)
    batch_order = sizes.copy()
    shuffle = random.Random(42)
    if kind == "batch_size":
        metadata["batch_order_seed"] = 42
    runs = []
    history = []
    for repeat in range(1, repeats + 1):
        if repeat % 2:
            shuffle.shuffle(batch_order)
        else:
            batch_order.reverse()
        for size in batch_order:
            methods = ("lora", "qlora") if (repeat + sizes.index(size)) % 2 else ("qlora", "lora")
            for method in methods:
                print(f"{repeat}/{repeats}  batch={size}  {method}", flush=True)
                with TemporaryDirectory() as temporary:
                    output = Path(temporary) / "run"
                    command = [
                        sys.executable, "-B", str(experiment / "train_skebob_qlora.py"),
                        "--device", "cuda", "--precision", "fp16", "--mode", method, "--output", str(output),
                    ]
                    if kind == "batch_size":
                        command.extend(["--batch-size", str(size), "--warmup-steps", str(warmup)])
                    if kind == "benchmark_smoke":
                        command.extend(["--max-steps", "2"])
                    subprocess.run(command, cwd=experiment, stdout=subprocess.DEVNULL, check=True,
                                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))
                    info = json.loads((output / "run.json").read_text())
                    with (output / "train_loss.csv").open(newline="") as file:
                        losses = list(csv.DictReader(file))
                    runs.append(collect_run(metadata, info, losses, repeat, size, method))
                    history.extend(dict(repeat=repeat, batch_size=size, method=method, **row) for row in losses)
    folder = result_folder(kind + "_")
    save_results(folder, metadata, runs, history)
    print(folder)
