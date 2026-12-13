import csv
import json
import statistics
import sys
import zipfile
from pathlib import Path

templates = Path(__file__).resolve().parent
root = Path.cwd()
sys.path.insert(0, str(templates.parent / "analysis"))
from analyze import soft


def rows(n):
    return list(csv.DictReader((root / (n + ".csv")).open(encoding="utf-8-sig")))


s = rows("fixed_stats/summary")
c = rows("fixed_stats/contrast")
temp = rows("fixed_stats/temperature")
tags = [["base"]] + [
    [a + str(b) for b in (101, 202, 303)] for a in ("reward", "varied")
]
D = {k: {} for k in ["stats", "ci", "temp", "cases"]}
fields = ("valid", "variety", "history", "history_self")
for dom in ["train", "transfer", "daily"]:
    D["stats"][dom] = [
        {k: float(r[k]) for k in fields} for r in s if r["domain"] == dom
    ]
    D["ci"][dom] = {
        r["key"]: [float(r[k]) for k in ("delta", "lo", "hi")]
        for r in c
        if r["domain"] == dom and r["contrast"] == "reward-base"
    }
    D["temp"][dom] = {}
    for T in ["0.7", "1", "1.3", "1.6", "2"]:
        D["temp"][dom][T] = [
            [
                statistics.mean(
                    float(r[k])
                    for r in temp
                    if r["tag"] in g
                    and r["domain"] == dom
                    and float(r["T"]) == float(T)
                )
                for k in fields[:3]
            ]
            for g in tags
        ]
    D["cases"][dom] = []
z = zipfile.ZipFile(root / "control.zip")
load = lambda k: json.loads(z.read(k + ".json"))
data = {
    x: {(r["id"], r["mode"], r["j"]): soft(r["z"]) for r in load(x)}
    for g in tags
    for x in g
}
for t in load("items"):
    d = t["domain"]
    ok = t["ok"]
    t["values"] = {}
    for m in ("history", "neutral", "cold"):
        by = []
        for j in ok:
            group = []
            for g in tags:
                a = [data[x][t["id"], m, j] for x in g]
                p = [statistics.mean(v) for v in zip(*a)]
                group.append(
                    [
                        round(v, 6)
                        for v in [
                            sum(p[i] for i in ok if i != j),
                            p[j],
                            sum(p[i] for i in range(6) if i not in ok),
                        ]
                    ]
                )
            by.append(group)
        t["values"][m] = by
    D["cases"][d].append(t)
D["ideas"] = []
blind = rows("blind")
ratings = rows("review")
for n in [39, 19, 42, 8, 29, 13, 10, 38, 34]:
    r = blind[n - 1]
    v = ratings[n - 1]
    D["ideas"].append([r["task"], r["example"], r["reply"], v["reason"] + "。"])
s = (
    (templates / "report.html")
    .read_text()
    .replace(
        "DATA_JSON",
        json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"),
    )
)
for k in ("LEAD", "ORDER", "PUBLIC"):
    src = templates / (k + ".html")
    if src.exists():
        s = s.replace("<!--" + k + "-->", src.read_text())
Path("report.zh-CN.html").write_text(s)
