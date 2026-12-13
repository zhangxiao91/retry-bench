"""Cross-check independent scoring implementations and the data in the web report."""

import csv
import json
import xml.etree.ElementTree as ET
from math import isclose
from pathlib import Path


def rows(filename):
    with open(filename, encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def validate():
    estimates = {
        (r["domain"], r["method"], r["key"]): r
        for r in rows("fixed_stats/retry_contrasts.csv")
    }
    labels = dict(
        ind="redraw",
        masked="delete_self",
        history="history_self",
        neutral="neutral_self",
        cold="cold_self",
        joint_same="same_rotation_joint",
        joint_rotated="independent_rotations_joint",
        advantage="vs_redraw",
        mask_diff="vs_delete_self",
        conditional_rotated="independent_rotations_cond",
    )
    count = 0
    for r in rows("fixed_stats/direct.csv"):
        if r["key"] not in labels:
            continue
        k = (r["domain"], r["method"] + "-base", labels[r["key"]])
        ref = estimates[k]
        for field in ("before", "after", "lo", "hi"):
            assert isclose(float(r[field]), float(ref[field]), abs_tol=1e-9), (k, field)
        count += 1
    assert count == 60
    text = Path("report.zh-CN.html").read_text(encoding="utf-8")
    assert all(
        marker not in text
        for marker in ["DATA_JSON", "<!--LEAD-->", "<!--ORDER-->", "<!--PUBLIC-->"]
    )
    data = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    assert {k: len(v) for k, v in data["cases"].items()} == {
        "daily": 160,
        "train": 160,
        "transfer": 160,
    }
    for group in data["cases"].values():
        for t in group:
            assert len(t["ok"]) == 3
            for mode in t["values"].values():
                assert len(mode) == 3
                for removed in mode:
                    assert len(removed) == 3
                    for row in removed:
                        assert abs(sum(row) - 1) < 2e-6
    ET.parse("retry.svg")
    print(
        "60 pairs of estimates agree. All 480 interactive cases pass probability checks."
    )


if __name__ == "__main__":
    validate()
