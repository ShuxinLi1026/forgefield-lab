import json
import tempfile
import unittest
from pathlib import Path

from industrial_agents.timeseries import daily_means, load_csv, summarize


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class TimeSeriesTests(unittest.TestCase):
    def test_shuffled_fixture_matches_answer_key(self):
        expected = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))["series"]
        frame = load_csv(FIXTURES / expected["file"])
        self.assertTrue(frame.index.is_monotonic_increasing)
        summary = summarize(frame)
        self.assertEqual(summary["shape"], [expected["row_count"], len(expected["numeric_columns"])])
        self.assertEqual(summary["missing_values_per_column"], expected["missing_values_per_column"])
        self.assertEqual(summary["basic_stats_sample"]["x"]["mean"], expected["mean_x"])
        for boundary in ("start", "end"):
            self.assertEqual(summary["time_range"][boundary].replace("T", " "), expected["time_range"][boundary])
        means = daily_means(frame, ["x", "y"])
        self.assertEqual(list(means.index.strftime("%Y-%m-%d")), list(expected["daily_mean_x"]))
        self.assertEqual(list(means.x), list(expected["daily_mean_x"].values()))
        self.assertEqual(list(means.y), [23.0, 71.0, 119.0])

    def test_custom_time_column_and_missing_measurement(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "mixed.csv"
            source.write_text("when,x,label\n2025-01-01 04:00,8,A\n2025-01-01 03:00,,B\n", encoding="utf-8")
            frame = load_csv(source, "when")
        self.assertEqual(frame.index.name, "when")
        self.assertEqual(summarize(frame)["missing_values_per_column"]["x"], 1)
        self.assertEqual(daily_means(frame).columns.tolist(), ["x"])
        self.assertEqual(daily_means(frame)["x"].tolist(), [8.0])
        with self.assertRaisesRegex(ValueError, "label"):
            daily_means(frame, ["label"])

    def test_bad_time_column_and_invalid_timestamp(self):
        with self.assertRaisesRegex(ValueError, "not_here"):
            load_csv(FIXTURES / "series.csv", "not_here")
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "invalid.csv"
            source.write_text("timestamp,x\nimpossible-date,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "timestamp"):
                load_csv(source)

    def test_unknown_measurement(self):
        frame = load_csv(FIXTURES / "series.csv")
        with self.assertRaisesRegex(ValueError, "pressure"):
            daily_means(frame, ["pressure"])
