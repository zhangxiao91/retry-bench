"""Resample question stems with replacement, retaining every menu in a sampled stem."""

import csv
import json
import random
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path


def grouped_interval(groups, n_boot=2000):
    rng = random.Random(1201)
    totals = [(sum(x), len(x)) for x in groups]
    replicates = []
    for _ in range(n_boot):
        picks = rng.choices(totals, k=len(totals))
        replicates.append(sum(a for a, b in picks) / sum(b for a, b in picks))
    replicates.sort()
    return replicates[int(0.025 * n_boot) - 1], replicates[int(0.975 * n_boot) - 1]


def run():
    out = Path("fixed_stats")
    with zipfile.ZipFile("control.zip") as f:
        tasks = json.loads(f.read("items.json"))
    with (out / "retry_items.csv").open() as f:
        stats = {(int(r["id"]), r["tag"]): r for r in csv.DictReader(f)}
    keys = (
        "valid",
        "redraw",
        "history_self",
        "delete_self",
        "vs_delete_self",
        "vs_redraw",
        "rotation_advantage",
    )
    with (out / "grouped.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "menus", "stems", "key", "delta", "lo", "hi"])
        for domain in ("train", "transfer", "daily"):
            for key in keys:
                groups = defaultdict(list)
                for t in tasks:
                    if t["domain"] != domain:
                        continue
                    i = t["id"]
                    before = float(stats[i, "base"][key])
                    after = statistics.mean(
                        float(stats[i, f"reward{s}"][key]) for s in (101, 202, 303)
                    )
                    groups[t["title"]].append(after - before)
                vals = [v for g in groups.values() for v in g]
                w.writerow(
                    [
                        domain,
                        len(vals),
                        len(groups),
                        key,
                        statistics.mean(vals),
                        *grouped_interval(groups.values()),
                    ]
                )


if __name__ == "__main__":
    run()
