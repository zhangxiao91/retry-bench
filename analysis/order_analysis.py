import csv
import json
import statistics
import sys
import zipfile
from statistics import fmean as mean

from analyze import soft
from public_analysis import paired


def analyze_order(control=False):
    z = zipfile.ZipFile("controlled_orders.zip" if control else "orders.zip")
    original = zipfile.ZipFile("control.zip" if control else "retrydata.zip")
    variants = (False,) if control else (False, True)
    tasks = {t["id"]: t for t in json.loads(original.read("items.json"))}
    results = {}
    rows = []
    for tag in ["base"] + [
        a + str(b) for a in ["reward", "varied"] for b in (101, 202, 303)
    ]:
        data = json.loads(z.read(tag + ".json"))
        assert len(data) == 6 * len(variants) * len(tasks)
        lookup = {(r["id"], r["k"], r["tr"]): r for r in data}
        orig = {
            r["id"]: r
            for r in json.loads(original.read(tag + ".json"))
            if r["mode"] == "first"
        }
        print(
            tag,
            "max same-prompt probability shift",
            max(
                abs(x - y)
                for i in tasks
                for x, y in zip(soft(orig[i]["z"]), soft(lookup[i, 0, False]["z"]))
            ),
        )
        for i, t in tasks.items():
            for tr in variants:
                P = []
                W = []
                winner = []
                for k in range(6):
                    p = soft(lookup[i, k, tr]["z"])
                    scores = [p[(j - k) % 6] for j in t["ok"]]
                    w = [x / sum(scores) for x in scores]
                    P.append(sum(scores))
                    W.append(w)
                    winner.append(w[min(range(3), key=lambda j: (t["ok"][j] - k) % 6)])
                same = mean(1 - sum(x * x for x in w) for w in W)
                shuffled = 1 - sum(mean(v) ** 2 for v in zip(*W))
                diff = shuffled - same
                assert abs(diff - sum(statistics.pvariance(v) for v in zip(*W))) < 1e-8
                results[tag, i, tr] = dict(
                    valid=mean(P),
                    first_valid=mean(winner),
                    within=same,
                    mixed=shuffled,
                    order_component=diff,
                )
    for tr in variants:
        for domain in ("train", "transfer", "daily"):
            ids = [i for i, t in tasks.items() if t["domain"] == domain]
            for key in results["base", ids[0], tr]:
                base = [results["base", i, tr][key] for i in ids]
                for cond in ("reward", "varied"):
                    v = [
                        mean(
                            results[cond + str(s), i, tr][key] for s in (101, 202, 303)
                        )
                        for i in ids
                    ]
                    delta, lo, hi = paired([x - y for x, y in zip(v, base)])
                    rows.append(
                        dict(
                            domain=domain,
                            translation=tr,
                            method=cond,
                            key=key,
                            base=mean(base),
                            after=mean(v),
                            delta=delta,
                            lo=lo,
                            hi=hi,
                        )
                    )
    with open(
        "statistics/order_control.csv" if control else "statistics/order.csv",
        "w",
        newline="",
    ) as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    analyze_order("--control" in sys.argv)
