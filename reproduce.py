"""Recompute all tables and the offline report without a GPU or network access."""

import csv
import math
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "build"
TABLES = {
    "scale/temperature.csv": "temperature.csv",
    "scale/paired_transfer.csv": "paired_transfer.csv",
    "scale/crossover.csv": "crossover.csv",
    "scale/pilot_gap.csv": "pilot_gap.csv",
    "fixed_stats/retry_contrasts.csv": "retry_contrasts.csv",
    "fixed_stats/grouped.csv": "grouped.csv",
    "fixed_stats/seeds.csv": "seeds.csv",
    "fixed_stats/summary.csv": "summary.csv",
    "statistics/format_check.csv": "format_check.csv",
    "statistics/order_control.csv": "order_control.csv",
    "statistics/chain_diff.csv": "chain_diff.csv",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def compare(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10)
    except ValueError:
        return False


def check_tables():
    for filename, reference in TABLES.items():
        actual = read(OUT / filename)
        expected = read(ROOT / "results" / reference)
        if len(actual) != len(expected):
            raise ValueError(f"Row count mismatch: {reference}")
        for n, (left, right) in enumerate(zip(actual, expected), 1):
            if len(left) != len(right) or not all(
                compare(x, y) for x, y in zip(left, right)
            ):
                raise ValueError(f"Result mismatch in {reference} at line {n}")
    print(f"Checked {len(TABLES)} reference tables.")


def run():
    if not __debug__:
        raise RuntimeError("Validation requires Python without -O.")
    OUT.mkdir(exist_ok=True)
    for f in (ROOT / "data").iterdir():
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z:
                if z.testzip() is not None:
                    raise ValueError(f"Unreadable archive {f.name}")
        if f.suffix in [".zip", ".csv"]:
            shutil.copyfile(f, OUT / f.name)
    (OUT / "statistics").mkdir(exist_ok=True)

    def call(name, *args):
        script = ROOT / ("report" if name == "render" else "analysis") / (name + ".py")
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(script), *args],
            cwd=OUT,
            check=True,
        )

    call("consistency", "control.zip", "retrydata.zip", "public.zip")
    call("retry_comparison", ".", "fixed_stats")
    call("grouped")
    call("analyze", "control.zip", "fixed_stats")
    call("comparisons")
    call("order_analysis", "--control")
    call("public_analysis", "public.zip")
    call("trajectory_analysis")
    call("format_check")
    for review in ("review.csv", "review2.csv"):
        call("blind", review)
    if read(OUT / "blind.csv") != read(ROOT / "data/blind.csv"):
        raise ValueError("Rating keys changed")
    call("figure")
    call("render")
    call("validate")
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "scale/study.py")], cwd=ROOT, check=True
    )
    check_tables()
    print(f"Report: {OUT / 'report.zh-CN.html'}")


if __name__ == "__main__":
    run()
