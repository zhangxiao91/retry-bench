import sys, json, unittest, ast, random, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scale"))
from design import make_menus, SEEN, FRESH
import paired_metrics as paired
from temperature import retry_only
from study import matched, load_pair, crossover


class PairedTests(unittest.TestCase):
    def test_generator(self):
        menus = make_menus()
        self.assertEqual(len(menus), 1080)
        self.assertEqual(len({t["block"] for t in menus}), 90)
        table = str.maketrans(SEEN, FRESH)
        for a, b in zip(menus[::2], menus[1::2]):
            self.assertEqual(a["ok"], b["ok"])
            self.assertEqual([o.translate(table) for o in a["options"]], b["options"])
            self.assertEqual(a["id"], b["id"])
            for m in (a, b):
                words = m["title"].split()
                start, end = words[5], words[9].rstrip(".")
                ok = [
                    i
                    for i, v in enumerate(m["options"])
                    if v.startswith(start + " -> ") and v.endswith(" -> " + end)
                ]
                self.assertEqual(ok, m["ok"])

    def test_no_menu_leakage(self):
        src = ast.parse((ROOT / "experiments/experiment.py").read_text())
        task = next(
            n for n in src.body if isinstance(n, ast.FunctionDef) and n.name == "task"
        )
        g = {"random": random}
        exec(compile(ast.Module(body=[task], type_ignores=[]), "task", "exec"), g)
        train = [g["task"](i) for i in range(2048)]
        with zipfile.ZipFile(ROOT / "data/control.zip") as z:
            pilot = json.loads(z.read("items.json"))
        menus = make_menus()
        sig = lambda m: (m["title"], tuple(sorted(m["options"])))
        self.assertEqual(len(set(map(sig, menus))), 1080)
        self.assertFalse(set(map(sig, train + pilot)) & set(map(sig, menus)))
        self.assertEqual(
            {t["title"] for t in train},
            {m["title"] for m in menus if m["group"] == "familiar"},
        )
        self.assertFalse(set(SEEN) & set(FRESH))

    def test_crossover(self):
        # An effect of test letters or of training alone must cancel.
        self.assertAlmostEqual(matched(4, 3, 2, 1), 0.0)
        self.assertAlmostEqual(matched(4, 1, 1, 4), 3.0)
        self.assertAlmostEqual(matched(-1, 2, 2, -1), -3.0)

    def test_changed_order_rejected(self):
        data = load_pair(ROOT / "data", "0.5B")
        data["B"][0]["id"] = -1
        with self.assertRaisesRegex(ValueError, "Menu pairs"):
            crossover(data)

    def test_coverage_against_enumeration(self):
        import itertools, math

        p = [0.1, 0.15, 0.2, 0.05, 0.12, 0.38]
        good = [1, 2, 5]
        for k in range(1, 5):
            one = two = 0.0
            for draws in itertools.product(range(6), repeat=k):
                count = len(set(draws).intersection(good))
                weight = math.prod(p[i] for i in draws)
                if count >= 1:
                    one += weight
                if count >= 2:
                    two += weight
            a, b = paired.coverage(p, good, k)
            self.assertAlmostEqual(a, one)
            self.assertAlmostEqual(b, two)

    def test_changed_temperature(self):
        import itertools

        first = [0.5, 0.25, 0.125, 0.125]
        later = [0.1, 0.4, 0.3, 0.2]
        good = [0, 1, 2]
        expected = [0.0, 0.0]
        for i, j, k in itertools.product(range(4), repeat=3):
            count = len({i, j, k}.intersection(good))
            for n in (1, 2):
                if count >= n:
                    expected[n - 1] += first[i] * later[j] * later[k]
        for a, b in zip(expected, retry_only(first, later, good, 3)):
            self.assertAlmostEqual(a, b)
        for a, b in zip(
            paired.coverage(first, good, 8), retry_only(first, first, good)
        ):
            self.assertAlmostEqual(a, b)

    def test_uniform(self):
        m, w = paired.metrics({"ok": [0, 2, 4]}, [[0.0] * 6 + [1.0]] * 4)
        self.assertAlmostEqual(m["redraw"], 1 / 3)
        self.assertAlmostEqual(m["mask"], 2 / 5)
        self.assertAlmostEqual(m["reranking"], 0)
        self.assertAlmostEqual(m["repeat_cost"], -1 / 15)
        self.assertAlmostEqual(m["gap"], m["repeat_cost"])

    def test_concentrated_policy(self):
        row = [60, 0, 0, -1, -2, -3, 1]
        m, w = paired.metrics({"ok": [0, 1, 2]}, [row] * 4)
        self.assertTrue(0.7 < m["mask"] < 1)
        self.assertAlmostEqual(m["repeat"], 1)
        self.assertAlmostEqual(m["reranking"], 0)


if __name__ == "__main__":
    unittest.main()
