"""Direct comparison on the same eligible first choice. No estimates of strategy labels."""

import csv
import json
import random
import zipfile
from statistics import fmean as mean

from analyze import soft

data = zipfile.ZipFile("control.zip")
o = zipfile.ZipFile("controlled_orders.zip")
items = json.loads(data.read("items.json"))
vals = {}


def norms(v):
    return sum(x * x for x in v)


def contrast(tag):
    raw = json.loads(data.read(tag + ".json"))
    p = {(r["id"], r["mode"], r["j"]): soft(r["z"]) for r in raw}
    shifts = {
        (r["id"], r["k"]): soft(r["z"]) for r in json.loads(o.read(tag + ".json"))
    }
    for t in items:
        i = t["id"]
        ok = t["ok"]
        a = p[i, "first", None]
        v = sum(a[j] for j in ok)
        w = {j: a[j] / v for j in ok}

        def good(x, j):
            return sum(x[k] for k in ok if k != j)

        def alt(m):
            return sum(w[j] * good(p[i, m, j], j) for j in ok)

        ind = sum(w[j] * good(a, j) for j in ok)
        masked = sum(
            w[j] * good(a, j) / sum(a[k] for k in range(6) if k != j) for j in ok
        )
        h = alt("history")
        s = [[shifts[i, k][(j - k) % 6] for j in ok] for k in range(6)]
        marginal = [mean(col) for col in zip(*s)]
        double = mean(sum(x) ** 2 for x in s)
        change = sum(marginal) ** 2 - norms(marginal)
        same = mean(sum(x) ** 2 - norms(x) for x in s)
        vals[tag, i] = dict(
            ind=ind,
            masked=masked,
            history=h,
            neutral=alt("neutral"),
            cold=alt("cold"),
            advantage=h - ind,
            mask_diff=h - masked,
            neutral_diff=h - alt("neutral"),
            joint_same=same,
            joint_rotated=change,
            rotated_difference=change - same,
            conditional_same=same / double,
            conditional_rotated=change / sum(marginal) ** 2,
        )


def interval(a, b):
    rng = random.Random(1201)
    diff = [x - y for x, y in zip(b, a)]
    boot = sorted(sum(rng.choices(diff, k=len(a))) / len(a) for _ in range(2000))
    return dict(
        before=mean(a), after=mean(b), change=mean(diff), lo=boot[49], hi=boot[1949]
    )


if __name__ == "__main__":
    for tag in ["base"] + [
        x + str(s) for x in ["reward", "varied"] for s in (101, 202, 303)
    ]:
        contrast(tag)
    result = []
    for d in ("train", "transfer", "daily"):
        ids = [t["id"] for t in items if t["domain"] == d]
        for cond in ["reward", "varied"]:
            for k in vals["base", ids[0]]:
                before = [vals["base", i][k] for i in ids]
                after = [
                    mean(vals[cond + str(s), i][k] for s in (101, 202, 303))
                    for i in ids
                ]
                row = dict(domain=d, method=cond, key=k, **interval(before, after))
                result.append(row)
                if cond == "reward":
                    print(
                        d,
                        k,
                        *[
                            round(row[c] * 100, 2)
                            for c in ["before", "after", "change", "lo", "hi"]
                        ],
                    )
    with open("fixed_stats/direct.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
