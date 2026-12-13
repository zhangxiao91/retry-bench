import csv
import json
import zipfile
from statistics import fmean as mean

from public_analysis import paired

z = zipfile.ZipFile("trajectory.zip")
load = lambda k: json.loads(z.read(k + ".json"))
chains = load("chains")
stats = []
groups = {}
diffs = []
for tag in [
    "base",
    "reward101",
    "reward202",
    "reward303",
    "varied101",
    "varied202",
    "varied303",
]:
    arr = load(tag)
    assert len(arr) == len(chains) == 192
    for chain, rows in zip(chains, arr):
        assert len(rows) == len(chain) == 4
        for k, (leg, row) in enumerate(zip(chain, rows)):
            assert k == 0 or leg["start"] == chain[k - 1]["end"]

            def legal(i):
                a, m, b = leg["paths"][i]["text"].split(" -> ")
                return a == leg["start"] and b == leg["end"]

            assert legal(row["pick"]) == row["valid"]
            assert (row["retry"] != row["prior"] and legal(row["retry"])) == row[
                "recovered"
            ]
            assert (
                row["fixed_pick"] != row["fixed_prior"] and legal(row["fixed_pick"])
            ) == row["fixed_ok"]
    per = {}
    for k in range(4):
        complete = [int(all(x["valid"] for x in r[: k + 1])) for r in arr]
        after = [int(ok and r[k]["recovered"]) for ok, r in zip(complete, arr)]
        fixed = [int(r[k]["fixed_ok"]) for r in arr]
        stats.append(
            dict(
                tag=tag,
                step=k + 1,
                n=len(arr),
                valid=sum(complete),
                joint=sum(after),
                fixed=sum(fixed),
            )
        )
        for key, data in [("valid", complete), ("joint", after), ("fixed", fixed)]:
            per[k + 1, key] = data
    groups[tag] = per
for k, v in groups["base"].items():
    for cond in ["reward", "varied"]:
        other = [
            mean(x) for x in zip(*(groups[cond + str(s)][k] for s in [101, 202, 303]))
        ]
        d, lo, hi = paired([a - b for a, b in zip(other, v)])
        diffs.append(
            dict(
                step=k[0],
                key=k[1],
                method=cond,
                base=mean(v),
                after=mean(other),
                delta=d,
                lo=lo,
                hi=hi,
            )
        )
for name, data in [("chains", stats), ("chain_diff", diffs)]:
    with open("statistics/" + name + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
