import argparse
from pathlib import Path

from benchmark import benchmark


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure how batch size affects LoRA and QLoRA.")
    parser.add_argument("experiment", type=Path, nargs="?", default=Path(__file__).with_name("Skebob_LoRA"))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=2)
    args = parser.parse_args()
    benchmark(args.experiment, "batch_size", args.repeats, args.batch_sizes, args.warmup_steps)
