"""Non-parsing and budget effects. Exact terminal answer is required for a scored item."""

import csv
import json
import zipfile
from pathlib import Path


def summarize():
    p = zipfile.ZipFile("public.zip")
    tasks = {t["id"]: t for t in json.loads(p.read("items.json"))}
    stats = []
    summary = []
    for fn in ("public.zip", "extended.zip"):
        if not Path(fn).is_file():
            continue
        z = zipfile.ZipFile(fn)
        bymodel = {}
        for k in ("r1", "scale", "pro"):
            rows = json.loads(
                z.read(k + ("_gen" if fn == "public.zip" else "") + ".json")
            )
            for r in rows:
                r["parse"] = int(r["eos"] and r["letter"] is not None)
                i = ord(r["letter"]) - 65 if r["parse"] else None
                r["valid"] = int(
                    bool(r["parse"] and i in tasks[r["id"]]["ok"] and i != r["j"])
                )
                r["domain"] = tasks[r["id"]]["domain"]
                r["repeat"] = int(i is not None and i == r["j"])
                r["invalid"] = r["parse"] - r["valid"] - r["repeat"]
            bymodel[k] = {(r["id"], r["mode"]): r for r in rows}
            assert len(bymodel[k]) == len(rows)
        ids = set(bymodel["r1"])
        assert ids == set(bymodel["pro"]) == set(bymodel["scale"])
        common = {
            i for i in ids if all(table[i]["parse"] for table in bymodel.values())
        }
        for k, table in bymodel.items():
            for domain in ("all", "daily", "transfer", "train"):
                for mode in ("all", "first", "cold", "history", "neutral"):
                    use = [
                        i
                        for i, r in table.items()
                        if (mode == "all" or r["mode"] == mode)
                        and (domain == "all" or r["domain"] == domain)
                    ]
                    if not use:
                        continue
                    matched = [i for i in use if i in common]
                    stats.append(
                        dict(
                            run=fn,
                            model=k,
                            domain=domain,
                            mode=mode,
                            n=len(use),
                            truncated=sum(not table[i]["eos"] for i in use),
                            **{
                                a: sum(table[i][a] for i in use)
                                for a in ["parse", "valid", "invalid", "repeat"]
                            },
                            common=len(matched),
                            valid_common=sum(table[i]["valid"] for i in matched),
                        )
                    )
    with open("statistics/format_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=stats[0])
        w.writeheader()
        w.writerows(stats)
    for r in stats:
        if r["mode"] == "all" and r["domain"] == "all":
            print(r)


if __name__ == "__main__":
    summarize()
