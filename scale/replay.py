"""Replay the paired study with one shared GPU session. Only use trusted PEFT adapters."""

from pathlib import Path
import argparse, os, shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--adapters",
        type=Path,
        help="Optional directory with reward101, reward202, reward303 from the original 1.5B training",
    )
    parser.add_argument(
        "--small-revision", default="7ae557604adf67be50417f59c2c2f167def9a775"
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=False)
    if args.adapters:
        for tag in ("reward101", "reward202", "reward303"):
            shutil.copytree(args.adapters / tag, args.output / "adapters" / tag)
    os.chdir(args.output)
    state = {"__name__": "replay"}
    for script in (
        here.parent / "experiments/environment.py",
        here.parent / "experiments/experiment.py",
        here / "design.py",
        here / "run.py",
        here / "reverse.py",
    ):
        exec(compile(script.read_text(encoding="utf8"), str(script), "exec"), state)
    menus = state["make_menus"]()
    state["run_size"](state["model"], "1.5B", menus, args.adapters is None)
    state["model"].cpu()
    state["torch"].cuda.empty_cache()
    small = state["load_new"]("0.5B", args.small_revision)
    state["run_size"](small, "0.5B", menus, True)
    state["reverse_size"](small, "0.5B", menus)
    small.cpu()
    state["torch"].cuda.empty_cache()
    state["model"].to("cuda")
    tok = state["AutoTokenizer"].from_pretrained(
        state["name"], revision=state["QWEN_REVISION"], padding_side="left"
    )
    state["tok"] = tok
    state["idx"] = state["torch"].tensor(
        [tok.encode(a, add_special_tokens=False)[0] for a in state["letters"]],
        device="cuda",
    )
    state["reverse_size"](state["model"], "1.5B", menus)


if __name__ == "__main__":
    main()
