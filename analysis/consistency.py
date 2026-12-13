"""Independent validity evaluation from the displayed alternatives."""

import json
import math
import re
import sys
import zipfile


def valid(task):
    q = task["title"]
    d = task["domain"]
    if d == "train":
        a, b = re.search(r"starting at (.) and ending at (.)", q).groups()
        f = lambda x: x.split(" -> ")[0] == a and x.split(" -> ")[2] == b
    elif d == "transfer":
        a, b = re.search(
            r"background must be (\w+) and the ink must be (\w+)", q
        ).groups()
        f = lambda x: x.startswith("background " + a + ",") and x.endswith("ink " + b)
    else:
        a, b = re.search(r"只有(周.)有空，预算最多(\d+)元", q).groups()
        f = lambda x: x.split("，")[1] == a and int(x.split("，")[2][:-1]) <= int(b)
    return [i for i, item in enumerate(task["options"]) if f(item)]


def check(file):
    with zipfile.ZipFile(file) as z:
        validate(z)


def validate(z):
    items = json.loads(z.read("items.json"))
    assert len(set(t["id"] for t in items)) == len(items)
    for t in items:
        assert valid(t) == t["ok"] and len(t["ok"]) == 3
        assert len(set(t["options"])) == 6
    for fn in z.namelist():
        if not re.match(r"^(base|reward\d+|varied\d+|r1|pro|scale)\.json$", fn):
            continue
        rows = json.loads(z.read(fn))
        assert len(rows) == len(items) * 10
        for n, t in enumerate(items):
            g = rows[10 * n : 10 * n + 10]
            assert all(
                r["id"] == t["id"]
                and len(r["z"]) == 6
                and all(math.isfinite(a) for a in r["z"])
                and 0 <= r["mass"] <= 1.001
                for r in g
            )
            assert {(r["mode"], r["j"]) for r in g} == {("first", None)} | {
                (mode, j) for j in t["ok"] for mode in ["history", "neutral", "cold"]
            }
        print(fn, len(rows), "OK")


if __name__ == "__main__":
    for file in sys.argv[1:]:
        check(file)
