import argparse
from pathlib import Path

from benchmark import benchmark


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run paired LoRA and QLoRA training.")
    parser.add_argument(
        "experiment", type=Path, nargs="?", default=Path(__file__).with_name("Skebob_LoRA"),
        help="Folder containing the team trainer",
    )
    run_options = parser.add_mutually_exclusive_group()
    run_options.add_argument("--repeats", type=int, default=5, help="Number of full pairs")
    run_options.add_argument("--smoke", action="store_true", help="Run two steps per method")
    args = parser.parse_args()
    if args.smoke:
        benchmark(args.experiment, "benchmark_smoke", 1)
    else:
        benchmark(args.experiment, "benchmark_full", args.repeats)
