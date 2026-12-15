"""Sensitivity to the decoding temperature on independent first-turn draws."""

import json
import zipfile
from collections import defaultdict
from statistics import fmean

from paired_metrics import prob, coverage


def retry_only(first, later, good, k=8):
    """Draw once from first. Draw k-1 times from later, regardless of the first answer."""
    if k < 2:
        raise ValueError("At least two draws are required")
    miss1 = sum(x for i, x in enumerate(first) if i not in good)
    miss2 = sum(x for i, x in enumerate(later) if i not in good)
    any_later, two_later = coverage(later, good, k - 1)
    two = miss1 * two_later + sum(
        first[i] * (1 - (miss2 + later[i]) ** (k - 1)) for i in good
    )
    return 1 - miss1 * (1 - any_later), two


def summarize(path, train):
    with zipfile.ZipFile(path) as z:
        model = json.loads(z.read("env.json"))["model"]
        menus = json.loads(z.read("menus.json"))
        rows = {
            tag: json.loads(z.read(tag + ".json"))[::4]
            for tag in ("base", "reward101", "reward202", "reward303")
        }
    grouped = defaultdict(list)
    for tag, records in rows.items():
        for m, row in zip(menus, records, strict=True):
            test = "A" if m["group"] == "familiar" else "B"
            first = prob(row)
            for t in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, float("inf")):
                p = prob([v / t for v in row[:6]] + [row[-1]])
                valid = sum(p[i] for i in m["ok"])
                any8, two8 = coverage(p, m["ok"], 8)
                mixed = retry_only(first, p, m["ok"])
                grouped[test, tag, t].append((valid, any8, two8, *mixed))
    result = []
    for test, tag, t in sorted(grouped):
        vals = grouped[test, tag, t]
        if len(vals) != 540:
            raise ValueError("Incomplete temperature group")
        scores = dict(
            zip(
                ("valid", "any_8", "two_8", "retry_only_any_8", "retry_only_two_8"),
                map(fmean, zip(*vals)),
            )
        )
        result.append(
            dict(
                size=model,
                train=train,
                test=test,
                tag=tag,
                temperature=t if t != float("inf") else "uniform",
                **scores,
            )
        )
    return result
