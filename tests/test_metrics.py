"""Check the definitions on hand-computable cases and the released menus."""

import json
import sys
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from analyze import metrics, soft
from consistency import valid
from grouped import grouped_interval


class RetryTest(unittest.TestCase):
    def test_logits_invariant_to_shift(self):
        self.assertEqual(soft([0, 1, 2]), soft([10000, 10001, 10002]))

    def test_uniform_policy(self):
        task = {"id": 0, "ok": [0, 1, 5]}
        rows = [
            dict(id=0, j=j, mode=m, z=[0] * 6, mass=1)
            for j, m in [(None, "first")]
            + [(j, m) for j in task["ok"] for m in ("cold", "neutral", "history")]
        ]
        m, w = metrics(task, rows)
        self.assertAlmostEqual(m["valid"], 0.5)
        self.assertAlmostEqual(m["variety"], 2 / 3)
        self.assertAlmostEqual(m["history_self"], 1 / 3)
        self.assertAlmostEqual(m["unconditional_pair"], 1 / 6)
        self.assertAlmostEqual(m["history_mask"], 2 / 5)
        self.assertAlmostEqual(m["history_repeat"], 1 / 6)
        self.assertAlmostEqual(m["history_bad"], 0.5)

    def test_stem_sampling(self):
        self.assertEqual(grouped_interval([[0.5, 0.5], [0.5]]), (0.5, 0.5))

    def test_menus(self):
        with zipfile.ZipFile(ROOT / "data/control.zip") as f:
            items = json.loads(f.read("items.json"))
        self.assertEqual(len(items), 480)
        self.assertEqual(len({t["id"] for t in items}), 480)
        for t in items:
            self.assertEqual(valid(t), t["ok"])
        self.assertEqual(
            {
                d: len({t["title"] for t in items if t["domain"] == d})
                for d in ["train", "transfer", "daily"]
            },
            dict(train=77, transfer=78, daily=41),
        )


if __name__ == "__main__":
    unittest.main()
