"""Score paired menus and bootstrap the 90 origin/destination blocks with equal weight."""

import argparse, csv, json, math, random, zipfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from design import make_menus


def prob(row):
    if (
        len(row) != 7
        or not all(math.isfinite(x) for x in row)
        or not 0 <= row[-1] <= 1.001
    ):
        raise ValueError("Expected six finite logits and valid letter mass")
    maximum = max(row[:6])
    vals = [math.exp(z - maximum) for z in row[:6]]
    return [x / sum(vals) for x in vals]


def coverage(first, good, k):
    """Exact chance of seeing one valid choice and two distinct valid choices."""
    miss = sum(x for i, x in enumerate(first) if i not in good)
    none = miss**k
    exactly_one = sum((miss + first[i]) ** k - none for i in good)
    return (1 - none, min(1.0, max(0.0, 1 - none - exactly_one)))


def metrics(menu, rows, prior=None):
    good = menu["ok"]
    first = prob(rows[0])
    valid = sum(first[i] for i in good)
    weights = [first[i] / valid for i in good]
    out = {
        "valid": valid,
        "diversity": 1 - sum(v * v for v in weights),
        "mass": rows[0][-1],
    }
    for k in (2, 4, 8, 16, 32, 64):
        out[f"any_{k}"], out[f"two_{k}"] = coverage(first, good, k)
    assert abs(out["two_2"] - valid**2 * out["diversity"]) < 1e-9
    alternatives = []
    for j, r in zip(good, rows[1:]):
        q = prob(r)
        keep = [k for k in good if k != j]
        allowed = [k for k in range(6) if k != j]
        old = sum(first[k] for k in keep)
        mask = old / sum(first[k] for k in allowed)
        revise = sum(q[k] for k in keep)
        repeat = q[j]
        invalid = sum(q[k] for k in range(6) if k not in good)
        if abs(revise + repeat + invalid - 1) > 1e-9:
            raise ValueError("Invalid event partition")
        # Enforce the same hard exclusion AFTER re-prompting as a second mechanism check.
        guarded = revise / sum(q[k] for k in allowed)
        alternatives.append(
            dict(
                redraw=old,
                mask=mask,
                revise=revise,
                repeat=repeat,
                invalid=invalid,
                guarded=guarded,
                gap=revise - mask,
                reranking=guarded - mask,
                repeat_cost=revise - guarded,
            )
        )
    if len(alternatives) != 3:
        raise ValueError("Expected three withdrawals")
    for key in alternatives[0]:
        out[key] = sum(p * a[key] for p, a in zip(weights, alternatives))
        out["fixed_" + key] = sum(
            p * a[key]
            for p, a in zip(weights if prior is None else prior, alternatives)
        )
    assert abs(out["redraw"] - valid * out["diversity"]) < 1e-9
    assert abs(out["gap"] - out["reranking"] - out["repeat_cost"]) < 1e-9
    return out, weights


def read_run(path):
    tags = ["base", "reward101", "reward202", "reward303"]
    with zipfile.ZipFile(path) as z:
        env = json.loads(z.read("env.json"))
        menus = json.loads(z.read("menus.json"))
        if menus != make_menus():
            raise ValueError("Menu or ordering differs from tested design")
        scores = {k: json.loads(z.read(k + ".json")) for k in tags}
    if not all(len(v) == 4 * len(menus) for v in scores.values()):
        raise ValueError("Incorrect length")
    per = []
    for n, m in enumerate(menus):
        prior = None
        for tag in tags:
            r, w = metrics(m, scores[tag][n * 4 : n * 4 + 4], prior)
            if tag == "base":
                prior = w
            per.append(
                dict(
                    size=env["model"],
                    id=m["id"],
                    block=m["block"],
                    group=m["group"],
                    tag=tag,
                    **r,
                )
            )
    return per


def contrasts(per):
    tags = ["reward101", "reward202", "reward303"]
    grouped = defaultdict(list)
    for r in per:
        grouped[r["group"], r["tag"], r["block"]].append(r)
    blocks = sorted({r["block"] for r in per})
    assert len(blocks) == 90 and all(len(x) == 6 for x in grouped.values())
    rng = random.Random(1512)
    samples = [rng.choices(range(len(blocks)), k=len(blocks)) for _ in range(2000)]
    result = []
    for metric in list(per[0])[5:]:

        def vector(group, tag):
            return [fmean(r[metric] for r in grouped[group, tag, b]) for b in blocks]

        def subtract(a, b):
            return [x - y for x, y in zip(a, b)]

        def record(group, base, trained):
            delta = subtract([fmean(t) for t in zip(*trained)], base)
            boot = sorted(sum(delta[k] for k in s) / len(blocks) for s in samples)
            result.append(
                dict(
                    size=per[0]["size"],
                    group=group,
                    metric=metric,
                    before=fmean(base),
                    after=fmean(fmean(t) for t in trained),
                    delta=fmean(delta),
                    lo=boot[49],
                    hi=boot[1949],
                    **{tag: fmean(subtract(t, base)) for t, tag in zip(trained, tags)},
                )
            )

        pre = {g: vector(g, "base") for g in ("familiar", "renamed")}
        post = {g: [vector(g, t) for t in tags] for g in pre}
        for g in pre:
            record(g, pre[g], post[g])
        record(
            "renamed-minus-familiar",
            subtract(pre["renamed"], pre["familiar"]),
            [subtract(x, y) for x, y in zip(post["renamed"], post["familiar"])],
        )
    return result


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--out", default=Path("build/scale"), type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    all_summaries = []
    for p in sorted(a.archives):
        rows = read_run(p)
        s = contrasts(rows)
        all_rows.extend(dict(archive=p.name, **r) for r in rows)
        all_summaries.extend(dict(archive=p.name, **r) for r in s)
        print(rows[0]["size"], len(rows), "menu-policy pairs")
        for r in s:
            if r["metric"] in (
                "valid",
                "revise",
                "mask",
                "gap",
                "reranking",
                "repeat_cost",
                "fixed_gap",
                "diversity",
            ):
                print(
                    r["group"],
                    r["metric"],
                    *(
                        round(r[c] * 100, 2)
                        for c in ("before", "after", "delta", "lo", "hi")
                    ),
                )
    write(a.out / "items.csv", all_rows)
    write(a.out / "summary.csv", all_summaries)
