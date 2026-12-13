import csv
import json
import random
import sys
import zipfile

z = zipfile.ZipFile("ideas.zip")
load = lambda n: json.loads(z.read(n + ".json"))
prompts = load("prompts")
data = {}
for tag in (
    "base",
    "reward101",
    "reward202",
    "reward303",
    "varied101",
    "varied202",
    "varied303",
):
    for r in load(tag):
        if r["mode"] != "history":
            continue
        data.setdefault((r["id"], r["text"].strip()), []).append(tag)
keys = sorted(data)
random.Random(121313).shuffle(keys)
with open("blind.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["no", "task", "example", "ban", "reply"])
    for n, (i, text) in enumerate(keys):
        w.writerow([n + 1, *prompts[i], text])
print("unique", len(keys))
if len(sys.argv) > 1:
    scores = {
        int(r["no"]): r["label"]
        for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))
    }
    assert set(scores) == set(range(1, len(keys) + 1))
    by = {}
    for n, (i, text) in enumerate(keys):
        label = scores[n + 1]
        assert label in ("A", "B", "C", "U")
        for tag in data[(i, text)]:
            by.setdefault(tag, {})[i] = label
    for tag, d in by.items():
        assert len(d) == len(prompts)
        print(tag, {k: list(d.values()).count(k) for k in "ABCU"})
