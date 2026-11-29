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
        [sys.executable, "-m", "industrial_agents.cli", str(SERIES), *args],
        cwd=cwd, capture_output=True, text=True, check=False,
    )


class DailyReportTests(unittest.TestCase):
    def test_report_contents_and_repeat_to_explicit_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "report"
            args = ["--columns", "x", "y", "--output-dir", str(output)]
            result = run_cli(temp, *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["shape"], [72, 4])
            with (output / "daily_means.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([float(row["x"]) for row in rows], [11.5, 35.5, 59.5])
            self.assertIn("Plotly.newPlot", (output / "daily_means.html").read_text(encoding="utf-8"))
            before = (output / "summary.json").read_bytes()
            self.assertNotEqual(run_cli(temp, *args).returncode, 0)
            self.assertEqual((output / "summary.json").read_bytes(), before)

    def test_invalid_column_creates_no_report(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "report"
            result = run_cli(temp, "--columns", "unknown", "--output-dir", str(output))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unknown", result.stderr)
            self.assertFalse(output.exists())

    def test_repeat_without_output_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            for _ in range(2):
                result = run_cli(temp, "--columns", "x")
                self.assertEqual(result.returncode, 0, result.stderr)
            reports = list((Path(temp) / "outputs").glob("*/daily_means.csv"))
            self.assertEqual(len(reports), 2)
