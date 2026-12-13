"""Usage: python3 retry_comparison.py path/to/RetryBench output_directory
Exact comparisons on matched menus. All strategies are conditional on a valid first choice unless named joint.
"""

import csv
import json
import math
import random
import statistics
import sys
import zipfile
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)


def soft(z):
    q = [math.exp(v - max(z)) for v in z]
    return [a / sum(q) for a in q]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def norm(x):
    return dot(x, x)


def write(name, data):
    with (out / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


ctrl = zipfile.ZipFile(root / "control.zip")
orders = zipfile.ZipFile(root / "controlled_orders.zip")
items = {t["id"]: t for t in json.loads(ctrl.read("items.json"))}
prior = {}
results = {}
rows = []
groups = {
    "base": ["base"],
    "reward": ["reward101", "reward202", "reward303"],
    "varied": ["varied101", "varied202", "varied303"],
}
for tag in sum(groups.values(), []):
    data = {
        (r["id"], r["mode"], r["j"]): soft(r["z"])
        for r in json.loads(ctrl.read(tag + ".json"))
    }
    rot = {
        (r["id"], r["k"]): soft(r["z"]) for r in json.loads(orders.read(tag + ".json"))
    }
    assert len(data) == 10 * len(items) and len(rot) == 6 * len(items), tag
    for i, t in items.items():
        ok = t["ok"]
        p = data[i, "first", None]
        assert p == rot[i, 0] and len(ok) == 3
        V = sum(p[j] for j in ok)
        w = [p[j] / V for j in ok]
        D = 1 - norm(w)
        if tag == "base":
            prior[i] = w
        s = dict(valid=V, D=D, redraw=V * D, redraw_joint=V * V * D)
        weight = [("self", w), ("fixed", prior[i]), ("equal", [1 / len(ok)] * len(ok))]
        mask = [
            sum(p[k] for k in ok if k != j) / sum(x for k, x in enumerate(p) if k != j)
            for j in ok
        ]
        for kind, weights in weight:
            s["delete_" + kind] = dot(weights, mask)
            for m in ["history", "neutral", "cold"]:
                g = [sum(data[i, m, j][k] for k in ok if k != j) for j in ok]
                s[m + "_" + kind] = dot(weights, g)
            s["vs_delete_" + kind] = s["history_" + kind] - s["delete_" + kind]
            s["vs_neutral_" + kind] = s["history_" + kind] - s["neutral_" + kind]
        s["history_joint"] = V * s["history_self"]
        s["delete_joint"] = V * s["delete_self"]
        s["vs_redraw"] = s["history_self"] - s["redraw"]
        X = [[rot[i, k][(j - k) % 6] for j in ok] for k in range(6)]
        mass = [sum(x) for x in X]
        avg = [mean(col) for col in zip(*X)]
        s["same_rotation_joint"] = mean(sum(x) ** 2 - norm(x) for x in X)
        s["independent_rotations_joint"] = sum(avg) ** 2 - norm(avg)
        s["same_rotation_cond"] = s["same_rotation_joint"] / mean(m * m for m in mass)
        s["independent_rotations_cond"] = (
            s["independent_rotations_joint"] / mean(mass) ** 2
        )
        s["rotation_advantage"] = (
            s["independent_rotations_joint"] - s["same_rotation_joint"]
        )
        assert (
            abs(
                s["rotation_advantage"]
                - (
                    sum(statistics.pvariance(x) for x in zip(*X))
                    - statistics.pvariance(mass)
                )
            )
            < 1e-8
        )
        results[tag, i] = s
        rows.append(dict(tag=tag, id=i, domain=t["domain"], **s))
write("retry_items.csv", rows)
contrasts = []
for d in ("train", "transfer", "daily"):
    ids = [i for i in items if items[i]["domain"] == d]
    rng = random.Random(1201)
    resamples = [rng.choices(range(len(ids)), k=len(ids)) for _ in range(2000)]
    for name in s:
        values = {
            group: [mean(results[tag, i][name] for tag in tags) for i in ids]
            for group, tags in groups.items()
        }
        for after, before in [
            ("reward", "base"),
            ("varied", "base"),
            ("varied", "reward"),
        ]:
            diff = [b - a for a, b in zip(values[before], values[after])]
            boot = sorted(sum(diff[j] for j in r) / len(ids) for r in resamples)
            contrasts.append(
                dict(
                    domain=d,
                    method=after + "-" + before,
                    key=name,
                    before=mean(values[before]),
                    after=mean(values[after]),
                    delta=mean(diff),
                    lo=boot[49],
                    hi=boot[1949],
                )
            )
write("retry_contrasts.csv", contrasts)
