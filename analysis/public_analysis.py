"""Score public checkpoints. Keep generated, forced and format failure rates separate."""

import csv
import json
import random
import sys
import zipfile
from statistics import fmean as mean

from analyze import metrics


def paired(values):
    r = random.Random(471)
    boot = sorted(mean(r.choices(values, k=len(values))) for _ in range(2000))
    return mean(values), boot[49], boot[1949]


def score(source):
    z = zipfile.ZipFile(source)
    read = lambda k: json.loads(z.read(k + ".json"))
    items = read("items")
    by_id = {t["id"]: t for t in items}
    table = []
    pairs = []
    defs = {}
    for tag in ["r1", "scale", "pro"]:
        predictions = read(tag)
        gen = read(tag + "_gen")
        lookup = {(r["id"], r["mode"]): r for r in gen}
        assert len(lookup) == len(gen)
        assert len(predictions) == len(items) * 10
        for n, t in enumerate(items):
            i = t["id"]
            d = t["domain"]
            v, _ = metrics(t, predictions[n * 10 : n * 10 + 10])
            defs[tag, d, i, "forced"] = v
            if (i, "first") not in lookup:
                continue
            v = {}
            for mode in ("first", "history", "neutral", "cold"):
                r = lookup[i, mode]
                l = ord(r["letter"]) - 65 if r["letter"] and r["eos"] else -1
                ok = l in t["ok"] and l != r["j"]
                v[mode] = int(ok)
                v[mode + "_strict"] = int(ok and r["format"] == "strict" and r["eos"])
                v[mode + "_parsed"] = int(l != -1)
                v[mode + "_repeat"] = int(l == r["j"])
                v[mode + "_timeout"] = int(not r["eos"])
                v[mode + "_tokens"] = r["length"]
            defs[tag, d, i, "generate"] = v
    for d in ["train", "transfer", "daily"]:
        for protocol in ["forced", "generate"]:
            for tag in ["r1", "scale", "pro"]:
                group = {
                    i: v
                    for (m, f, i, p), v in defs.items()
                    if (m, f, p) == (tag, d, protocol)
                }
                for k in next(iter(group.values())):
                    scores = [v[k] for v in group.values()]
                    table.append(
                        dict(
                            domain=d,
                            protocol=protocol,
                            tag=tag,
                            measure=k,
                            value=mean(scores),
                            n=len(scores),
                        )
                    )
                    if tag == "r1":
                        continue
                    vals = [
                        v[k] - defs["r1", d, i, protocol][k] for i, v in group.items()
                    ]
                    delta, lo, hi = paired(vals)
                    pairs.append(
                        dict(
                            domain=d,
                            protocol=protocol,
                            contrast=tag + "-r1",
                            key=k,
                            delta=delta,
                            lo=lo,
                            hi=hi,
                        )
                    )
    for fn, rows in [("public_summary.csv", table), ("public_diff.csv", pairs)]:
        with open("statistics/" + fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in table:
        if r["measure"] in (
            "valid",
            "variety",
            "history",
            "first",
            "history_parsed",
            "choice_mass",
        ):
            print(
                r["domain"], r["protocol"], r["tag"], r["measure"], round(r["value"], 3)
            )


if __name__ == "__main__":
    score(sys.argv[1])
