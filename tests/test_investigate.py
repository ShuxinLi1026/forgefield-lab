import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from forgefield.investigate import investigate, main


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
HAS_TRENDS = all(importlib.util.find_spec(name) for name in ("sklearn", "statsmodels"))


@unittest.skipUnless(HAS_TRENDS, "Install the trends extra to run investigation tests.")
class InvestigationTests(unittest.TestCase):
    def test_id_links_and_same_time_records_are_distinct(self):
        report, chart = investigate(FIXTURES, "找出 DEMO-A 的设备P-101的异常时刻及对应记录")
        first, second = report["observations"]
        self.assertEqual((first["timestamp"], first["value"]), ("2025-01-02T11:00:00", 98.0))
        self.assertEqual((second["timestamp"], second["value"]), ("2025-01-03T10:00:00", 88.0))
        self.assertEqual([item["event_id"] for item in first["id_links"]], ["EV-A-001"])
        self.assertEqual([item["event_id"] for item in first["same_time_records"]], ["OBS-A-009"])
        self.assertFalse(second["id_links"] or second["same_time_records"])
        source = first["id_links"][0]["document"]
        self.assertEqual(source["file"], "events/ev-a-001.md")
        self.assertIn("EV-A-001", source["quote"])
        manual, = report["manuals"]
        self.assertEqual(manual["section"], "测试上限")
        self.assertIn("80°C", manual["quote"])
        self.assertEqual(len(chart.data[1].x), 2)

    def test_same_equipment_in_other_site_stays_scoped(self):
        report, _ = investigate(FIXTURES, "找设备 P-101 的异常", plant_id="DEMO-B")
        observation, = report["observations"]
        self.assertEqual(observation["value"], 62.0)
        self.assertEqual([item["event_id"] for item in observation["id_links"]], ["EV-B-001"])
        self.assertFalse(observation["same_time_records"] or report["manuals"])
        self.assertNotIn("DEMO-A", json.dumps(report))
        with self.assertRaisesRegex(ValueError, "请指定一个厂区和设备"):
            investigate(FIXTURES, "找设备 P-101 的异常")
        with self.assertRaisesRegex(ValueError, "不一致"):
            investigate(FIXTURES, "找 DEMO-B 的 P-101", plant_id="DEMO-A")

    def test_cross_site_id_in_measurement_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "case"
            shutil.copytree(FIXTURES, root)
            metadata_path = root / "events/series-metadata.json"
            spec = json.loads(metadata_path.read_text(encoding="utf-8"))
            spec["event_links"][0]["event_id"] = "EV-B-001"
            metadata_path.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "无法在本厂区设备和时间点核对"):
                investigate(root, "查 DEMO-A 的 P-101")

    def test_reference_elsewhere_does_not_verify_a_conflicting_manual(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "case"
            shutil.copytree(FIXTURES, root)
            manual = root / "documents/sop-a.md"
            manual.write_text(
                "# P-101 规程\n\n## 适用范围\n\n设备 P-101，工厂 DEMO-A。\n\n"
                "## 测试上限\n\nDEMO-B 的 P-101 上限为 65°C。\n", encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "冲突标识 DEMO-B"):
                investigate(root, "查 DEMO-A 的 P-101")

    def test_requested_time_filters_markers_and_distinguishes_missing_samples(self):
        report, chart = investigate(FIXTURES, "查 DEMO-A 的 P-101", at="2025-01-02 11:00")
        self.assertTrue(report["requested_measurement_present"])
        self.assertEqual(len(chart.data[1].x), 1)
        missing, chart = investigate(FIXTURES, "查 DEMO-A 的 P-101", at="2025-01-04 11:00")
        self.assertIs(missing["requested_measurement_present"], False)
        self.assertFalse(missing["observations"])
        self.assertEqual(len(chart.data[1].x), 0)
        with self.assertRaisesRegex(ValueError, "具体时间"):
            investigate(FIXTURES, "查 DEMO-A 的 P-101 在 2025-01-02 的异常")

    def test_cli_writes_a_new_offline_chart_and_report_for_requested_time(self):
        question = "DEMO-A 的 P-101 在 2025-01-02 11:00 的尖峰对应哪条事件？"
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "report"
            args = [question, "--data-root", str(FIXTURES), "--destination", str(target)]
            self.assertEqual(main(args), 0)
            stored = json.loads((target / "investigation.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["requested_time"], "2025-01-02T11:00:00")
            self.assertEqual(len(stored["observations"]), 1)
            self.assertIn("Plotly.newPlot", (target / stored["chart"]).read_text(encoding="utf-8"))
            before = (target / "investigation.json").read_bytes()
            with self.assertRaises(SystemExit):
                main(args)
            self.assertEqual((target / "investigation.json").read_bytes(), before)
