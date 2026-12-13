"""Standard-library analysis. python3 analyze.py retrydata.zip"""

import csv
import json
import math
import random
import statistics
import sys
import zipfile
from pathlib import Path

mean = statistics.fmean


def soft(x, T=1):
    e = [math.exp((a - max(x)) / T) for a in x]
    return [a / sum(e) for a in e]


def metrics(t, rows, first=None, temp=1):
    ok = t["ok"]
    assert len(set(ok)) == 3
    assert len(rows) == 10 and all(r["id"] == t["id"] for r in rows)
    p = soft(rows[0]["z"], temp)
    good = sum(p[i] for i in ok)
    w = [p[i] / good for i in ok]
    a = {("first", None): p}
    for r in rows[1:]:
        a[r["mode"], r["j"]] = soft(r["z"], temp)
    d = dict(
        valid=good,
        choice_mass=rows[0]["mass"],
        variety=1 - sum(v * v for v in w),
        coverage4=sum(1 - (1 - v) ** 4 for v in w),
        unconditional_pair=good * good * (1 - sum(v * v for v in w)),
    )
    for mode in ("cold", "neutral", "history"):
        q = [a[mode, i] for i in ok]
        repeat = [z[i] for z, i in zip(q, ok)]
        switch = [sum(z[k] for k in ok if k != i) for z, i in zip(q, ok)]
        bad = [sum(z[k] for k in range(6) if k not in ok) for z in q]
        assert all(abs(x + y + z - 1) < 1e-6 for x, y, z in zip(repeat, switch, bad))
        d[mode] = mean(switch)
        d[mode + "_repeat"] = mean(repeat)
        d[mode + "_bad"] = mean(bad)
        d[mode + "_self"] = sum(v * z for v, z in zip(w, switch))
        d[mode + "_fixed"] = sum(
            v * z for v, z in zip(first if first is not None else w, switch)
        )
        d[mode + "_mask"] = mean(
            v / (v + b) if v + b else 0 for v, b in zip(switch, bad)
        )
    d["anchor"] = d["history"] - d["neutral"]
    d["selection"] = d["history_self"] - d["history_fixed"]
    return d, w


def analyze(source, out):
    out.mkdir(exist_ok=True)
    z = zipfile.ZipFile(source)
    read = lambda k: json.loads(z.read(k + ".json"))
    tests = read("items")
    assert len(tests) == len(set(t["id"] for t in tests))
    groups = {
        "base": ["base"],
        "reward": ["reward" + str(i) for i in [101, 202, 303]],
        "varied": ["varied" + str(i) for i in [101, 202, 303]],
    }
    basew = {}
    rows = []
    each = {}
    temps = []
    for method, tags in groups.items():
        for tag in tags:
            raw = read(tag)
            assert len(raw) == 10 * len(tests)
            for n, t in enumerate(tests):
                rr = raw[10 * n : 10 * n + 10]
                v, w = metrics(t, rr, basew.get(t["id"]))
                if method == "base":
                    basew[t["id"]] = w
                each[tag, t["id"]] = v
                rows.append(dict(tag=tag, id=t["id"], domain=t["domain"], **v))
            for T in [0.7, 1, 1.3, 1.6, 2.0]:
                for dom in ["train", "transfer", "daily"]:
                    vs = [
                        metrics(t, raw[10 * n : 10 * n + 10], temp=T)[0]
                        for n, t in enumerate(tests)
                        if t["domain"] == dom
                    ]
                    temps.append(
                        dict(
                            tag=tag,
                            domain=dom,
                            T=T,
                            **{
                                k: mean(r[k] for r in vs)
                                for k in [
                                    "valid",
                                    "history",
                                    "neutral",
                                    "variety",
                                    "history_self",
                                ]
                            },
                        )
                    )

    def write(file, data):
        with (out / file).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)

    write("per_item.csv", rows)
    write("temperature.csv", temps)
    report = []
    diffs = []
    seeds = []
    for dom in ["train", "transfer", "daily"]:
        items = [t["id"] for t in tests if t["domain"] == dom]
        rng = random.Random(1213)
        samples = [rng.choices(range(len(items)), k=len(items)) for _ in range(2000)]
        bygroup = {}
        for method, tags in groups.items():

            def vector(k):
                return [mean(each[tag, i][k] for tag in tags) for i in items]

            d = {k: vector(k) for k in v}
            bygroup[method] = d
            report.append(
                dict(
                    domain=dom,
                    method=method,
                    n=len(items),
                    **{k: mean(vals) for k, vals in d.items()},
                )
            )
            for tag in tags:
                seeds.append(
                    dict(
                        domain=dom,
                        tag=tag,
                        **{k: mean(each[tag, i][k] for i in items) for k in v},
                    )
                )
        for a, b in [("reward", "base"), ("varied", "base"), ("varied", "reward")]:
            for k in v:
                delta = [x - y for x, y in zip(bygroup[a][k], bygroup[b][k])]
                boot = sorted(sum(delta[i] for i in ix) / len(items) for ix in samples)
                diffs.append(
                    dict(
                        domain=dom,
                        contrast=a + "-" + b,
                        key=k,
                        delta=mean(delta),
                        lo=boot[49],
                        hi=boot[1949],
                    )
                )
    write("summary.csv", report)
    write("contrast.csv", diffs)
    write("seeds.csv", seeds)
    for r in report:
        print(
            r["domain"],
            r["method"],
            " ".join(
                k + "=%.3f" % r[k]
                for k in [
                    "valid",
                    "variety",
                    "history",
                    "neutral",
                    "history_self",
                    "history_repeat",
                    "history_bad",
                ]
            ),
        )


if __name__ == "__main__":
    analyze(sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "statistics"))
