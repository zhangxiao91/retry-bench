"""Opt-in GPU replay, executed in a fresh directory with one shared namespace."""

from pathlib import Path
import argparse
import os


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="A new directory. Reusing a previous run is not allowed.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include open prompts, public checkpoints and four-leg routes.",
    )
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=False)
    os.chdir(args.output)
    stages = ["environment", "experiment", "main"]
    if args.full:
        stages += ["ideas", "checkpoints"]
    stages += ["order"]
    if args.full:
        stages += ["trajectory"]
    stages += ["position_control"]
    if args.full:
        stages += ["extended"]
    state = {"__name__": "__main__"}
    for stage in stages:
        path = source / (stage + ".py")
        print(f"Running {stage}", flush=True)
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), state)


if __name__ == "__main__":
    run()
