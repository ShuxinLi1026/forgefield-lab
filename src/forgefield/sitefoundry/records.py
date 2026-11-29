from __future__ import annotations

import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .model import ROLES, Equipment, Record, SiteRun, present_values, sensor_tag, write_json


TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_MEASUREMENTS = (
    ("TE", 1500, 50, "°C", ("EAF", "REF", "BOILER")),
    ("P", 105, 10, "kPa", ("EAF", "BOILER", "GASCLN")),
    ("W_pow", 25, 5, "MW", ("EAF", "CRUSH")),
    ("I", 70, 10, "kA", ("EAF",)),
    ("W_tap", 50, 5, "tons", ("EAF",)),
    ("F_o2", 500, 50, "Nm³/h", ("REF",)),
    ("W_load", 100, 20, "t/h", ("CRUSH",)),
    ("A_co", 5, 2, "%", ("GASCLN",)),
)


def write_excel(path: Path, rows: list[Record] | pd.DataFrame) -> None:
    table = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    table.to_excel(path, index=False, engine="openpyxl")


def _date_range(start: datetime, end: datetime) -> str:
    return f"{start:%Y%m%d}_to_{end:%Y%m%d}"


def _measurements(key: str, mean: float, deviation: float, count: int) -> np.ndarray:
    if key == "W_tap":
        values = np.zeros(count)
        taps = max(0, count // 96 + random.randint(-2, 2))
        indexes = sorted(random.sample(range(count), min(count, taps)))
        for index in indexes:
            values[index] = np.random.normal(mean, deviation)
    else:
        values = np.random.normal(mean, deviation, count)
        if count >= 6 and key == "TE" and random.random() < 0.1:
            start = random.randint(0, count - 6)
            values[start:start + 5] += np.random.uniform(100, 250)
        if count >= 6 and key == "P" and random.random() < 0.05:
            start = random.randint(0, count - 6)
            values[start:start + 5] -= np.random.uniform(20, 40)
    return np.maximum(values, 0)


def write_telemetry(run: SiteRun, days: int = 7, interval_minutes: int = 15) -> None:
    specs = {
        "YRD": ("CRUSH", "Crusher"), "RFL": ("REF", "Refinery"),
        "FUM": ("GASCLN", "GasCleaner"), "SRV": ("BOILER", "Boiler"),
    }
    end = datetime.now()
    start = end - timedelta(days=days)
    date_range = _date_range(start, end)
    timestamps = pd.date_range(start, end, freq=f"{interval_minutes}min")

    for area in run.site.areas:
        if area == "MLT":
            run.equipment.extend(
                Equipment(run.equipment_tag(area, "EAF", number), "EAF")
                for number in range(1, run.site.furnace_count + 1)
            )
        elif area in specs:
            prefix, kind = specs[area]
            run.equipment.append(Equipment(run.equipment_tag(area, prefix), kind))

    for equipment in run.equipment:
        columns = {"timestamp": timestamps}
        sensor_tags = []
        counters: Counter[str] = Counter()
        # The reference compares the display type with the measurement codes.
        # Only EAF matches, so the other equipment tables have a timestamp alone.
        for key, mean, deviation, unit, kinds in _MEASUREMENTS:
            if equipment.kind not in kinds:
                continue
            measurement_type = key.split("_")[0]
            counters[measurement_type] += 1
            tag = sensor_tag(equipment.tag, measurement_type, counters[measurement_type])
            columns[tag] = _measurements(key, mean, deviation, len(timestamps))
            columns[f"{tag}_unit"] = unit
            sensor_tags.append(tag)

        table = pd.DataFrame(columns)
        name = f"{equipment.tag}-telemetry-{date_range}"
        csv_file = run.path("telemetry", f"{name}.csv")
        xlsx_file = csv_file.with_suffix(".xlsx")
        table.to_csv(csv_file, index=False)
        write_excel(xlsx_file, table)
        description = f"Time series sensor data for {equipment.tag} ({equipment.kind}). Tags: {', '.join(sensor_tags)}"
        for path in (csv_file, xlsx_file):
            run.add_file(path, description, date_range, tags=[equipment.tag])


def _alarms(run: SiteRun, start: datetime, days: int) -> list[Record]:
    alarm_types = (
        "High Temperature", "Low Pressure", "Power Fluctuation", "Equipment Offline",
        "High CO Level", "Low Flow", "Vibration High", "Leak Detected",
    )
    alarms = []
    for _ in range(random.randint(120, 180)):
        tag = run.random_tag()
        kind = random.choice(alarm_types)
        priority = random.choice(("Low", "Medium", "High", "Critical"))
        acknowledged = priority != "Critical" and random.choice((True, False))
        timestamp = start + timedelta(days=random.randrange(days), seconds=random.randint(0, 86400))
        alarms.append({
            "AlarmID": run.event_id("SIG"), "Timestamp": timestamp.strftime(TIME_FORMAT),
            "EquipmentTag": tag, "AlarmType": kind, "Priority": priority,
            "Message": f"{priority} priority: {kind} detected on {tag}.",
            "Acknowledged": acknowledged,
            "Resolved": acknowledged and random.choice((True, False, False)),
            "TriggeredDowntimeID": None, "TriggeredMaintenanceID": None,
        })
    return alarms


def _downtime(run: SiteRun, start: datetime, days: int) -> list[Record]:
    reasons = (
        "Unplanned Maintenance", "Planned Maintenance", "Equipment Failure", "Operator Error",
        "No Raw Material", "Utility Outage", "Safety Stop",
    )
    events = []
    count = random.randint(30, 50)
    possible_alarms = [
        row for row in run.alarms
        if row["Priority"] in ("High", "Critical") and not row["Resolved"] and random.random() < 0.6
    ]
    linked_alarms = random.sample(possible_alarms, min(count // 2, len(possible_alarms)))
    for index in range(count):
        event_id = run.event_id("INT")
        if index < len(linked_alarms):
            alarm = linked_alarms[index]
            alarm["TriggeredDowntimeID"] = event_id
            alarm_id = alarm["AlarmID"]
            tag = alarm["EquipmentTag"]
            reason = random.choice(("Unplanned Maintenance", "Equipment Failure", "Safety Stop"))
            started = datetime.strptime(alarm["Timestamp"], TIME_FORMAT)
            started += timedelta(minutes=random.randint(5, 60))
        else:
            alarm_id = None
            tag = run.random_tag()
            reason = random.choice(reasons)
            started = start + timedelta(days=random.randrange(days), hours=random.randrange(24))
        duration = round(random.uniform(4, 72) if reason.startswith("Planned") else random.uniform(0.5, 24), 1)
        events.append({
            "DowntimeID": event_id, "EquipmentTag": tag,
            "StartTime": started.strftime(TIME_FORMAT),
            "EndTime": (started + timedelta(hours=duration)).strftime(TIME_FORMAT),
            "DurationHours": duration, "Reason": reason,
            "TriggeringAlarmID": alarm_id, "RelatedMWO_ID": None,
        })
    return events


def _maintenance(run: SiteRun, start: datetime, days: int) -> list[Record]:
    actions = ("Repair", "Replace Component", "Inspect", "Calibrate", "Clean", "Lubricate", "Install Upgrade", "Troubleshoot")
    technicians = ("J. Olsen", "M. Hansen", "L. Pedersen", "A. Nilsen", "S. Eriksen", "T. Nguyen")
    parts = (
        "None", "Filter XYZ", "Sensor ABC", "Bearing 123", "Electrode Clamp",
        "Refractory Brick", "Pump Seal", "Valve Actuator", "Control Module",
    )
    count = random.randint(55, 85)
    alarms = [
        row for row in run.alarms
        if row["Priority"] != "Low" and not row["Resolved"] and random.random() < 0.4
    ]
    downtime = [
        row for row in run.downtime
        if ("Maintenance" in row["Reason"] or "Failure" in row["Reason"]) and random.random() < 0.7
    ]
    linked = random.sample(alarms, min(count // 4, len(alarms)))
    linked.extend(random.sample(downtime, min(count // 3, len(downtime))))
    random.shuffle(linked)
    entries = []
    for index in range(count):
        work_order = run.event_id("SVC")
        alarm_id = downtime_id = None
        event = linked[index] if index < len(linked) else None
        if event is None:
            tag = run.random_tag()
            kind = random.choice(("Preventive", "Predictive", "Corrective", "Improvement"))
            when = (start + timedelta(days=random.randrange(days))).date()
            description = f"{kind} check/action on {tag.rsplit('-', 1)[-1]}."
        elif "AlarmID" in event:
            tag = event["EquipmentTag"]
            alarm_id = event["AlarmID"]
            kind = random.choice(("Corrective", "Breakdown"))
            when = datetime.strptime(event["Timestamp"], TIME_FORMAT).date() + timedelta(days=random.randint(0, 2))
            description = f"Address alarm {alarm_id} ({event['AlarmType']})."
            event["TriggeredMaintenanceID"] = work_order
            event["Resolved"] = True
        else:
            tag = event["EquipmentTag"]
            downtime_id = event["DowntimeID"]
            kind = "Corrective" if "Unplanned" in event["Reason"] else "Planned Maintenance"
            when = datetime.strptime(event["StartTime"], TIME_FORMAT).date()
            description = f"Maintenance during downtime {downtime_id} ({event['Reason']})."
            event["RelatedMWO_ID"] = work_order

        used = random.choice(parts)
        entries.append({
            "MWO_ID": work_order, "Date": when.isoformat(), "EquipmentTag": tag, "MaintenanceType": kind,
            "Description": f"{random.choice(actions)} performed. {description}",
            "Technician": random.choice(technicians), "DurationHours": round(random.uniform(2, 16) if kind == "Preventive" else random.uniform(1, 8), 1),
            "PartsUsed": used, "Cost": round(random.uniform(50, 2500) + (500 if used != "None" else 0), 2),
            "Status": "Completed", "TriggeringAlarmID": alarm_id, "RelatedDowntimeID": downtime_id,
        })
    return entries


def _batches(run: SiteRun, start: datetime, days: int) -> list[Record]:
    furnaces = [equipment.tag for equipment in run.equipment if equipment.kind == "EAF"]
    batches = []
    for _ in range(random.randint(50, 70)):
        alloy = random.choice(("FeMn-HC", "SiMn-Std", "FeMn-MC"))
        when = start + timedelta(days=random.randrange(days))
        raw_material = {
            "ManganeseOre_kg": round(random.uniform(8000, 12000)),
            "Coke_kg": round(random.uniform(2000, 3000)),
            "Quartz_kg": round(random.uniform(500, 1500)) if "SiMn" in alloy else 0,
            "FeScrap_kg": round(random.uniform(1000, 2000)) if "FeMn" in alloy else 0,
            "Flux_CaO_kg": round(random.uniform(200, 500)),
        }
        batches.append({
            "BatchID": run.event_id("LOT"), "Date": f"{when:%Y-%m-%d}",
            "AlloyType": alloy, "FurnaceTag": random.choice(furnaces), **raw_material,
            "Energy_kWh": round(random.uniform(25000, 40000) * random.uniform(0.95, 1.05)),
            "TapWeight_tons": round(sum(raw_material.values()) * random.uniform(0.5, 0.7) / 1000 * random.uniform(0.9, 1.1), 2),
            "Mn_content_pct_Target": round(random.uniform(65, 78), 1),
            "Si_content_pct_Target": round(random.uniform(14, 20) if "SiMn" in alloy else random.uniform(0.5, 1.5), 1),
            "C_content_pct_Target": round(random.uniform(6, 7.5) if "HC" in alloy else random.uniform(1, 2), 1),
            "Operator": random.choice(ROLES),
        })
    return batches


def write_operations_ledger(run: SiteRun, days: int = 90) -> None:
    end = datetime.now()
    start = end - timedelta(days=days)
    period = _date_range(start, end)
    month = f"{end:%Y%m}"
    folder = "operations"
    code = run.code

    run.alarms = _alarms(run, start, days)
    run.downtime = _downtime(run, start, days)
    run.maintenance = _maintenance(run, start, days)
    run.batches = _batches(run, start, days)

    alarm_file = run.path(folder, f"{code}-signal-history-{period}.json")
    alarm_sheet = alarm_file.with_suffix(".xlsx")
    write_json(alarm_file, run.alarms)
    write_excel(alarm_sheet, run.alarms)
    for path in (alarm_file, alarm_sheet):
        run.add_file(path, "Alarm records log.", period, tags=present_values(run.alarms, "EquipmentTag"), links={
            "DowntimeID": present_values(run.alarms, "TriggeredDowntimeID"),
            "MWO_ID": present_values(run.alarms, "TriggeredMaintenanceID"),
        })

    downtime_file = run.path(folder, f"{code}-interruption-ledger-{period}.xlsx")
    write_excel(downtime_file, run.downtime)
    run.add_file(downtime_file, "Equipment interruption ledger.", period, category="interruptions",
                 tags=present_values(run.downtime, "EquipmentTag"), links={
                     "AlarmID": present_values(run.downtime, "TriggeringAlarmID"),
                     "MWO_ID": present_values(run.downtime, "RelatedMWO_ID"),
                 })

    maintenance_file = run.path(folder, f"{code}-service-orders-{month}.xlsx")
    write_excel(maintenance_file, run.maintenance)
    run.add_file(maintenance_file, f"Maintenance Work Order logs for {month}.", month,
                 tags=present_values(run.maintenance, "EquipmentTag"), links={
                     "AlarmID": present_values(run.maintenance, "TriggeringAlarmID"),
                     "DowntimeID": present_values(run.maintenance, "RelatedDowntimeID"),
                 })

    batch_file = run.path(folder, f"{code}-lot-journal-{month}.xlsx")
    write_excel(batch_file, run.batches)
    run.add_file(batch_file, f"Production batch reports for {month}.", month,
                 tags=present_values(run.batches, "FurnaceTag"))
