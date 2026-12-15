"""Compute the same decomposition on the original 480 menus using the fixed-length records."""

import json, zipfile
from pathlib import Path
from statistics import fmean
from paired_metrics import metrics, write


def compare_pilot(archive):
    tags = ["base", "reward101", "reward202", "reward303"]
    all_results = []
    with zipfile.ZipFile(archive) as z:
        menus = json.loads(z.read("items.json"))
        scores = {tag: json.loads(z.read(tag + ".json")) for tag in tags}
    for k, t in enumerate(menus):
        prior = None
        for tag in tags:
            selected = [
                r
                for r in scores[tag][10 * k : 10 * k + 10]
                if r["mode"] in ("first", "history")
            ]
            assert all(r["id"] == t["id"] for r in selected)
            assert [r["j"] for r in selected] == [None] + t["ok"]
            m, w = metrics(t, [r["z"] + [r["mass"]] for r in selected], prior)
            if tag == "base":
                prior = w
            all_results.append(dict(group=t["domain"], id=t["id"], tag=tag, **m))
    result = []
    for group in ("train", "transfer", "daily"):
        for metric in list(all_results[0])[3:]:
            before = fmean(
                r[metric]
                for r in all_results
                if r["group"] == group and r["tag"] == "base"
            )
            after = fmean(
                r[metric]
                for r in all_results
                if r["group"] == group and r["tag"] != "base"
            )
            result.append(
                dict(
                    group=group,
                    metric=metric,
                    before=before,
                    after=after,
                    delta=after - before,
                )
            )
    return result


if __name__ == "__main__":
    Path("build/scale").mkdir(parents=True, exist_ok=True)
    write(Path("build/scale/pilot.csv"), compare_pilot("data/control.zip"))
