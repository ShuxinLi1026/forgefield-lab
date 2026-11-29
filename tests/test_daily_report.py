import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SERIES = Path(__file__).resolve().parents[1] / "fixtures" / "series.csv"


def run_cli(cwd, *args):
    return subprocess.run(
        [sys.executable, "-m", "forgefield.daily_report", str(SERIES), *args],
        cwd=cwd, capture_output=True, text=True, check=False,
    )


class DailyReportTests(unittest.TestCase):
    def test_report_contents_and_repeat_to_explicit_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "report"
            args = ["--signals", "x", "y", "--destination", str(output)]
            result = run_cli(temp, *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((output / "dataset_profile.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["shape"], [72, 4])
            with (output / "day_average.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([float(row["x"]) for row in rows], [11.5, 35.5, 59.5])
            self.assertIn("Plotly.newPlot", (output / "day_average.html").read_text(encoding="utf-8"))
            before = (output / "dataset_profile.json").read_bytes()
            self.assertNotEqual(run_cli(temp, *args).returncode, 0)
            self.assertEqual((output / "dataset_profile.json").read_bytes(), before)

    def test_invalid_column_creates_no_report(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "report"
            result = run_cli(temp, "--signals", "unknown", "--destination", str(output))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unknown", result.stderr)
            self.assertFalse(output.exists())

    def test_repeat_without_output_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            for _ in range(2):
                result = run_cli(temp, "--signals", "x")
                self.assertEqual(result.returncode, 0, result.stderr)
            reports = list((Path(temp) / "forgefield_runs" / "offline").glob("*/day_average.csv"))
            self.assertEqual(len(reports), 2)
