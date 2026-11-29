import importlib.util
import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from industrial_agents.generator import generate_dataset


_EXTRA = ("docx", "matplotlib", "openpyxl", "PIL", "pptx", "reportlab")


@unittest.skipUnless(all(importlib.util.find_spec(module) for module in _EXTRA), "Install the generator extra")
class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        previous_state = random.getstate()
        try:
            random.seed(1729)
            index = generate_dataset(cls.root)
        finally:
            random.setstate(previous_state)
        cls.inventory = json.loads(index.read_text(encoding="utf-8"))

    def test_three_plants_have_the_reference_materials_and_valid_paths(self):
        categories = {
            "Sensor_Data", "Operational_Logs", "Downtime_Logs", "Lab_Analysis",
            "Reports_SOPs", "Environmental_Data", "Diagrams_Visuals", "Safety_Data", "RCA_Reports",
        }
        formats = {"CSV", "XLSX", "JSON", "PDF", "DOCX", "PNG", "PPTX"}
        self.assertEqual({entry["plant_code"] for entry in self.inventory}, {"ENP", "ENS", "ENK"})
        for plant in ("ENP", "ENS", "ENK"):
            records = [entry for entry in self.inventory if entry["plant_code"] == plant]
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
            paths.append(entry["file_path"])
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(set(paths), {
            path.relative_to(self.root).as_posix()
            for path in self.root.glob("*/*/*") if path.is_file()
        })

    def test_reference_sensor_layout_and_sampling(self):
        import pandas as pd
        from openpyxl import load_workbook

        furnace_counts = Counter()
        for entry in self.inventory:
            if entry["category"] != "Sensor_Data" or entry["file_format"] != "CSV":
                continue
            path = self.root / entry["file_path"]
            table = pd.read_csv(path, parse_dates=["timestamp"])
            interval = table["timestamp"].diff().dropna()
            self.assertEqual(len(table), 673)
            self.assertTrue((interval == pd.Timedelta(minutes=15)).all())
            equipment_tag = entry["equipment_tags"][0]
            if "-EAF" in equipment_tag:
                furnace_counts[entry["plant_code"]] += 1
                suffixes = ["TE-001", "P-001", "W-001", "I-001", "W-002"]
                points = [f"{equipment_tag}-{suffix}" for suffix in suffixes]
                self.assertEqual(
                    list(table.columns),
                    ["timestamp"] + [name for tag in points for name in (tag, f"{tag}_unit")],
                )
                self.assertTrue((table[points] >= 0).all().all())
            else:
                self.assertEqual(list(table.columns), ["timestamp"])
            xlsx = load_workbook(path.with_suffix(".xlsx"), read_only=True)
            try:
                self.assertEqual(xlsx.active.max_row, 674)
                self.assertEqual(xlsx.active.max_column, len(table.columns))
            finally:
                xlsx.close()
        self.assertEqual(furnace_counts, {"ENP": 2, "ENS": 2, "ENK": 1})

    def test_reports_link_to_rows_and_have_readable_files(self):
        from docx import Document
        from openpyxl import load_workbook
        from PIL import Image
        from pptx import Presentation

        plant = self.root / "ENP"
        alarm_path = next(plant.glob("Operational_Logs/*AlarmRecords*.json"))
        alarms = {row["AlarmID"]: row for row in json.loads(alarm_path.read_text())}

        def sheet_rows(pattern):
            workbook = load_workbook(next(plant.glob(pattern)), read_only=True)
            try:
                values = workbook.active.values
                header = next(values)
                return [dict(zip(header, row)) for row in values]
            finally:
                workbook.close()

        downtime = {row["DowntimeID"]: row for row in sheet_rows("Operational_Logs/*DowntimeLog*.xlsx")}
        orders = {row["MWO_ID"]: row for row in sheet_rows("Operational_Logs/*MaintenanceLog*.xlsx")}
        batches = {row["BatchID"]: row for row in sheet_rows("Operational_Logs/*BatchReports*.xlsx")}
        lab_rows = sheet_rows("Lab_Analysis/*LabAnalysis*.xlsx")
        self.assertEqual({row["ProductionBatchID"] for row in lab_rows}, batches.keys())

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

        rca = next(entry for entry in self.inventory if entry["plant_code"] == "ENP"
                   and entry["category"] == "RCA_Reports" and entry["file_format"] == "DOCX")
        rca_path = self.root / rca["file_path"]
        paragraphs = [paragraph.text for paragraph in Document(str(rca_path)).paragraphs]
        trigger = next(line.split(": ", 1)[1] for line in paragraphs if line.startswith("Triggering Event ID: "))
        records, key = (downtime, "DowntimeID") if trigger.startswith("DWT-") else (orders, "MWO_ID")
        self.assertIn(trigger, rca["linked_ids"][key])
        tag = records[trigger]["EquipmentTag"]
        self.assertEqual(rca["equipment_tags"], [tag])
        self.assertTrue(any(plant.glob(f"Sensor_Data/{tag}_sensor_data_*.csv")))

        summary = next(plant.glob(f"RCA_Reports/{rca_path.name.split('_')[0]}_RCASummary.pptx"))
        slides = Presentation(str(summary)).slides
        self.assertEqual(len(slides), 4)
        self.assertIn(trigger, slides[0].shapes.title.text)
        with Image.open(next(plant.glob("Diagrams_Visuals/*Safety_Checklist*.png"))) as image:
            self.assertEqual(image.size, (800, 600))
            image.verify()
        sop = next(plant.glob("Reports_SOPs/SOP-*.pdf"))
        self.assertTrue(sop.read_bytes().startswith(b"%PDF-"))
        self.assertTrue(sop.read_bytes().rstrip().endswith(b"%%EOF"))


if __name__ == "__main__":
    unittest.main()
