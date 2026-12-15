"""Recompute the two-by-two study and the pilot breakdown, with no GPU dependencies."""

import argparse
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from design import SEEN, FRESH
from paired_metrics import contrasts, read_run, write
from pilot import compare_pilot
from temperature import summarize

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("reward101", "reward202", "reward303")
LABELS = {"familiar": "A", "renamed": "B", "renamed-minus-familiar": "B-A"}


def matched(aa, ab, ba, bb):
    """Mean change when train and test alphabets match, minus when they differ."""
    return ((aa - ab) + (bb - ba)) / 2


def crossover(data):
    # Each block contains exactly the same six structures in both alphabet sets.
    grouped = defaultdict(list)
    for train, rows in data.items():
        for r in rows:
            grouped[train, LABELS[r["group"]], r["block"], r["tag"]].append(r)
    blocks = sorted({key[2] for key in grouped})
    if len(blocks) != 90 or len(grouped) != 90 * 4 * 4:
        raise ValueError("Incomplete two-by-two study")
    for b in blocks:
        ids = [
            tuple(r["id"] for r in entries)
            for key, entries in grouped.items()
            if key[2] == b
        ]
        if len(set(ids)) != 1 or len(set(ids[0])) != 6:
            raise ValueError("Menu pairs do not match")
    rng = random.Random(1512)
    samples = [rng.choices(range(90), k=90) for _ in range(2000)]
    result = []
    for metric in list(data["A"][0])[5:]:

        def change(train, test, block, tag):
            before = grouped[train, test, block, "base"]
            after = grouped[train, test, block, tag]
            return fmean(y[metric] - x[metric] for x, y in zip(before, after))

        by_seed = {}
        for tag in SEEDS:
            by_seed[tag] = [
                matched(*(change(a, b, k, tag) for a, b in ("AA", "AB", "BA", "BB")))
                for k in blocks
            ]
        vec = [fmean(x) for x in zip(*by_seed.values())]
        boot = sorted(sum(vec[k] for k in s) / 90 for s in samples)
        result.append(
            dict(
                size=data["A"][0]["size"],
                metric=metric,
                matched_minus_crossed=fmean(vec),
                lo=boot[49],
                hi=boot[1949],
                **{k: fmean(v) for k, v in by_seed.items()},
            )
        )
    return result


def load_pair(folder, size):
    data = {}
    for prefix, train, letters in [("paired", "A", SEEN), ("reverse", "B", FRESH)]:
        path = folder / f"{prefix}_{size}.zip"
        with zipfile.ZipFile(path) as z:
            env = json.loads(z.read("env.json"))
            if (
                env["model"] != f"Qwen/Qwen2.5-{size}-Instruct"
                or env.get("training_alphabet", SEEN) != letters
            ):
                raise ValueError(f"Unexpected condition in {path}")
            identity = (env["revision"], z.read("base.json"), z.read("menus.json"))
            if train == "A":
                reference = identity
            elif identity != reference:
                raise ValueError(f"Initial scores or evaluation menus differ in {path}")
        data[train] = read_run(path)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "build/scale")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    results = []
    effects = []
    temperatures = []
    for size in ("0.5B", "1.5B"):
        data = load_pair(args.data, size)
        for train, rows in data.items():
            prefix = "paired" if train == "A" else "reverse"
            temperatures.extend(summarize(args.data / f"{prefix}_{size}.zip", train))
            for row in contrasts(rows):
                results.append(dict(train=train, test=LABELS[row.pop("group")], **row))
        effects.extend(crossover(data))
    write(args.out / "paired_transfer.csv", results)
    write(args.out / "crossover.csv", effects)
    write(args.out / "temperature.csv", temperatures)
    write(args.out / "pilot_gap.csv", compare_pilot(ROOT / "data/control.zip"))
    for r in effects:
        if r["metric"] in (
            "gap",
            "mask",
            "revise",
            "diversity",
            "valid",
            "reranking",
            "repeat_cost",
            "fixed_gap",
        ):
            print(
                r["size"],
                r["metric"],
                *[
                    round(100 * r[k], 2)
                    for k in ("matched_minus_crossed", "lo", "hi", *SEEDS)
                ],
            )


if __name__ == "__main__":
    main()
