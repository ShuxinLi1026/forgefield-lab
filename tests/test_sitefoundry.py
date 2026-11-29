import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from forgefield.sitefoundry import simulate_sites
from forgefield.sitefoundry.model import SITES


_EXTRA = ("docx", "matplotlib", "openpyxl", "PIL", "pptx", "reportlab")
_EVALUATION_INSTALLED = all(importlib.util.find_spec(module) for module in ("sklearn", "statsmodels"))
_AS_OF = datetime(2026, 11, 29, 12)


@unittest.skipUnless(all(importlib.util.find_spec(module) for module in _EXTRA), "Install the simulation extra")
class SiteFoundryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name) / "primary"
        index = simulate_sites(cls.root, seed=1729, as_of=_AS_OF, evaluate_anomalies=_EVALUATION_INSTALLED)
        cls.inventory = json.loads(index.read_text(encoding="utf-8"))

    def test_sites_have_all_material_categories_and_valid_paths(self):
        categories = {
            "telemetry", "operations", "interruptions", "assay", "operations_docs",
            "emissions", "site_views", "incident_files", "event_review",
        }
        formats = {"CSV", "XLSX", "JSON", "PDF", "DOCX", "PNG", "PPTX"}
        layouts = {
            "RVM": "YRD MLT RFL POUR FUM SRV QA WRK STO",
            "RGH": "YRD MLT RFL FUM SRV QA WRK",
            "BXC": "YRD MLT FUM SRV RES QA WRK",
        }
        site_codes = set(layouts)
        self.assertEqual({code: " ".join(site.areas) for code, site in SITES.items()}, layouts)
        self.assertTrue((self.root / "site_manifest.json").exists())
        self.assertEqual({entry["plant_code"] for entry in self.inventory}, site_codes)
        for site in site_codes:
            records = [entry for entry in self.inventory if entry["plant_code"] == site]
            self.assertEqual({entry["category"] for entry in records}, categories)
            self.assertEqual({entry["file_format"] for entry in records}, formats)

        paths = []
        for entry in self.inventory:
            path = self.root / entry["file_path"]
            self.assertTrue(path.is_file(), path)
            self.assertEqual(path.relative_to(self.root).parts[0], entry["plant_code"])
            self.assertEqual(path.suffix[1:].upper(), entry["file_format"])
            self.assertTrue(entry["date_range"])
            self.assertTrue(all(tag.startswith(entry["plant_code"] + "-") for tag in entry["equipment_tags"]))
            self.assertTrue(
                all(tag.split("-")[1] in "YRD MLT RFL POUR FUM SRV RES QA WRK STO".split()
                    for tag in entry["equipment_tags"])
            )
            paths.append(entry["file_path"])
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(set(paths), {
            path.relative_to(self.root).as_posix()
            for path in self.root.glob("*/*/*") if path.is_file()
        })

    def test_telemetry_layout_and_sampling(self):
        import pandas as pd
        from openpyxl import load_workbook

        furnace_counts = Counter()
        configurations = {
            "EAF": ("TE-001", "P-001", "W-001", "I-001", "W-002"),
            "CRUSH": ("W-001", "W-002", "V-001"), "REF": ("TE-001", "F-001"),
            "BOILER": ("TE-001", "P-001", "L-001"), "GASCLN": ("P-001", "A-001"),
        }
        for entry in self.inventory:
            if entry["category"] != "telemetry" or entry["file_format"] != "CSV":
                continue
            path = self.root / entry["file_path"]
            table = pd.read_csv(path, parse_dates=["timestamp"])
            interval = table["timestamp"].diff().dropna()
            self.assertEqual(len(table), 673)
            self.assertTrue((interval == pd.Timedelta(minutes=15)).all())
            self.assertEqual(table["timestamp"].iloc[-1], _AS_OF)
            equipment_tag = entry["equipment_tags"][0]
            self.assertTrue(path.name.startswith(f"{equipment_tag}-telemetry-"))
            kind = equipment_tag.split("-")[-1].rstrip("0123456789")
            if kind == "EAF":
                self.assertTrue(equipment_tag.startswith(entry["plant_code"] + "-MLT-EAF"))
                furnace_counts[entry["plant_code"]] += 1
            points = [f"{equipment_tag}-{suffix}" for suffix in configurations[kind]]
            self.assertEqual(
                list(table.columns),
                ["timestamp"] + [name for tag in points for name in (tag, f"{tag}_unit")],
            )
            self.assertTrue((table[points] >= 0).all().all())
            xlsx = load_workbook(path.with_suffix(".xlsx"), read_only=True)
            try:
                self.assertEqual(xlsx.active.max_row, 674)
                self.assertEqual(xlsx.active.max_column, len(table.columns))
                self.assertEqual(xlsx.properties.created, _AS_OF)
            finally:
                xlsx.close()
        self.assertEqual(furnace_counts, {"RVM": 2, "RGH": 2, "BXC": 1})

    def test_reports_link_to_rows_and_have_readable_files(self):
        from docx import Document
        from openpyxl import load_workbook
        from PIL import Image
        from pptx import Presentation

        site_root = self.root / "RVM"
        alarm_path = next(site_root.glob("operations/*-signal-history-*.json"))
        alarms = {row["AlarmID"]: row for row in json.loads(alarm_path.read_text())}
        self.assertTrue(all(identifier.startswith("SIG-RVM-") for identifier in alarms))

        def sheet_rows(pattern):
            workbook = load_workbook(next(site_root.glob(pattern)), read_only=True)
            try:
                values = workbook.active.values
                header = next(values)
                return [dict(zip(header, row)) for row in values]
            finally:
                workbook.close()

        downtime = {row["DowntimeID"]: row for row in sheet_rows("operations/*-interruption-ledger-*.xlsx")}
        orders = {row["MWO_ID"]: row for row in sheet_rows("operations/*-service-orders-*.xlsx")}
        batches = {row["BatchID"]: row for row in sheet_rows("operations/*-lot-journal-*.xlsx")}
        lab_rows = sheet_rows("assay/*-assay-sheet-*.xlsx")
        self.assertEqual({row["ProductionBatchID"] for row in lab_rows}, batches.keys())
        self.assertTrue(all(identifier.startswith("LOT-RVM-") for identifier in batches))
        self.assertTrue(all(row["AnalysisDate"] >= batches[row["ProductionBatchID"]]["Date"] for row in lab_rows))

        linked_downtime = [row for row in downtime.values() if row["TriggeringAlarmID"]]
        self.assertTrue(linked_downtime)
        for row in linked_downtime:
            alarm = alarms[row["TriggeringAlarmID"]]
            self.assertEqual(alarm["TriggeredDowntimeID"], row["DowntimeID"])
            self.assertEqual(alarm["EquipmentTag"], row["EquipmentTag"])
        linked_orders = [row for row in orders.values() if row["RelatedDowntimeID"]]
        self.assertTrue(linked_orders)
        for row in linked_orders:
            self.assertEqual(downtime[row["RelatedDowntimeID"]]["RelatedMWO_ID"], row["MWO_ID"])

        review = next(entry for entry in self.inventory if entry["plant_code"] == "RVM"
                      and entry["category"] == "event_review" and entry["file_format"] == "DOCX")
        review_path = self.root / review["file_path"]
        paragraphs = [paragraph.text for paragraph in Document(str(review_path)).paragraphs]
        self.assertIn("Rivermere Works", paragraphs[0])
        trigger = next(line.split(": ", 1)[1] for line in paragraphs if line.startswith("Triggering Event ID: "))
        if trigger.startswith("HSE-"):
            self.assertIn(trigger, review["linked_ids"]["IncidentID"])
            incident = next(site_root.glob(f"incident_files/{trigger}-incident-file.docx"))
            incident_lines = [paragraph.text for paragraph in Document(str(incident)).paragraphs]
            tag = next(line.split(": ", 1)[1] for line in incident_lines if line.startswith("Equipment Involved: "))
        else:
            records, key = (downtime, "DowntimeID") if trigger.startswith("INT-") else (orders, "MWO_ID")
            self.assertIn(trigger, review["linked_ids"][key])
            tag = records[trigger]["EquipmentTag"]
        self.assertEqual(review["equipment_tags"], [tag])
        self.assertTrue(any(site_root.glob(f"telemetry/{tag}-telemetry-*.csv")))

        summary = review_path.with_name(review_path.name.replace("-causal-review.docx", "-review-deck.pptx"))
        slides = Presentation(str(summary)).slides
        self.assertEqual(len(slides), 4)
        self.assertIn(trigger, slides[0].shapes.title.text)
        with Image.open(next(site_root.glob("site_views/*-inspection-card-*.png"))) as image:
            self.assertEqual(image.size, (800, 600))
            image.verify()
        instruction = next(site_root.glob("operations_docs/WI-*.pdf"))
        self.assertIn(instruction.name.split("-")[2], {"MLT", "YRD", "QA", "RFL"})
        self.assertTrue(instruction.read_bytes().startswith(b"%PDF-"))
        self.assertTrue(instruction.read_bytes().rstrip().endswith(b"%%EOF"))

        incidents = {path.name.removesuffix("-incident-file.docx") for path in site_root.glob("incident_files/*.docx")}
        valid_ids = {
            "AlarmID": alarms, "ActiveAlarmID": alarms, "DowntimeID": downtime, "MWO_ID": orders,
            "BatchID": batches, "ProductionBatchID": batches, "IncidentID": incidents,
        }
        for entry in self.inventory:
            if entry["plant_code"] == "RVM":
                for field, links in entry["linked_ids"].items():
                    self.assertTrue(all(identifier in valid_ids[field] for identifier in links), entry)

    def test_repeat_with_equivalent_reference_in_another_destination(self):
        repeat = Path(self.temp.name) / "repeat"
        local_offset = timezone(timedelta(hours=8))
        reference = datetime(2026, 11, 29, 20, tzinfo=local_offset)
        simulate_sites(repeat, seed=1729, as_of=reference, evaluate_anomalies=_EVALUATION_INSTALLED)
        first_paths = {path.relative_to(self.root) for path in self.root.rglob("*") if path.is_file()}
        second_paths = {path.relative_to(repeat) for path in repeat.rglob("*") if path.is_file()}
        self.assertEqual(first_paths, second_paths)
        for path in sorted(first_paths):
            self.assertTrue((self.root / path).read_bytes() == (repeat / path).read_bytes(), str(path))
        metadata = json.loads((self.root / "foundry_run.json").read_text())
        self.assertEqual(metadata["seed"], 1729)
        self.assertEqual(metadata["as_of"], _AS_OF.isoformat())

    def test_truth_windows_have_the_recorded_amplitudes_in_telemetry(self):
        import numpy as np
        import pandas as pd

        truth = json.loads((self.root / "anomaly_truth.json").read_text())
        self.assertEqual(truth["window_bounds"], "inclusive")
        anomalies = truth["anomalies"]
        self.assertEqual(Counter(event["plant_code"] for event in anomalies), {"RVM": 2, "RGH": 2, "BXC": 2})
        self.assertEqual(Counter(event["kind"] for event in anomalies), {"temperature_spike": 3, "pressure_drop": 3})
        for event in anomalies:
            frame = pd.read_csv(self.root / event["telemetry_path"], parse_dates=["timestamp"]).set_index("timestamp")
            selected = frame.loc[event["start_time"]:event["end_time"]]
            sensor = event["sensor_tag"]
            self.assertTrue(sensor.startswith(event["equipment_tag"] + "-"))
            self.assertEqual(len(selected), event["sample_count"])
            self.assertEqual(selected.index[-1] - selected.index[0], pd.Timedelta(minutes=60))
            self.assertEqual(selected[f"{sensor}_unit"].unique().tolist(), [event["unit"]])
            self.assertEqual(event["amplitude"] > 0, event["kind"] == "temperature_spike")
            expected = np.asarray(event["baseline_values"]) + event["amplitude"]
            np.testing.assert_allclose(selected[sensor].to_numpy(), expected, rtol=1e-12)

    @unittest.skipUnless(_EVALUATION_INSTALLED, "Install the trends extra")
    def test_evaluation_counts_hits_and_false_alarms(self):
        evaluation = json.loads((self.root / "anomaly_evaluation.json").read_text())
        counts = evaluation["points"]
        self.assertEqual(evaluation["parameters"], {"contamination": 0.05, "n_estimators": 100, "random_state": 42})
        self.assertEqual(evaluation["channels_scored"], 21)
        self.assertEqual(counts["true_positives"] + counts["false_negatives"], 30)
        self.assertGreater(counts["false_positives"], 0)
        self.assertEqual(counts["true_positives"] + counts["false_positives"] + counts["false_negatives"] + counts["true_negatives"], 673 * 21)
        self.assertAlmostEqual(counts["precision"], counts["true_positives"] / (counts["true_positives"] + counts["false_positives"]))
        self.assertEqual(evaluation["intervals"]["total"], 6)
        self.assertEqual(evaluation["intervals"]["hit"], sum(row["detected"] for row in evaluation["interval_results"]))


if __name__ == "__main__":
    unittest.main()
