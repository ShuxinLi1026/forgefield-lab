from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .model import ROLES, Equipment, Record, SiteRun, present_values, sensor_tag, write_json


TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

@dataclass(frozen=True)
class Measurement:
    code: str
    index: int
    mean: float
    deviation: float
    unit: str
    intermittent: bool = False


_MEASUREMENTS = {
    "EAF": (
        Measurement("TE", 1, 1500, 50, "°C"), Measurement("P", 1, 105, 10, "kPa"),
        Measurement("W", 1, 25, 5, "MW"), Measurement("I", 1, 70, 10, "kA"),
        Measurement("W", 2, 50, 5, "tons", intermittent=True),
    ),
    "CRUSH": (
        Measurement("W", 1, 100, 20, "t/h"), Measurement("W", 2, 20, 5, "MW"),
        Measurement("V", 1, 5, 1.2, "mm/s"),
    ),
    "REF": (Measurement("TE", 1, 1600, 50, "°C"), Measurement("F", 1, 500, 50, "Nm³/h")),
    "BOILER": (
        Measurement("TE", 1, 400, 20, "°C"), Measurement("P", 1, 110, 10, "kPa"),
        Measurement("L", 1, 75, 10, "%"),
    ),
    "GASCLN": (Measurement("P", 1, 105, 10, "kPa"), Measurement("A", 1, 5, 2, "%")),
}
_INJECTED_SAMPLES = 5
_ANOMALY_KINDS = {"TE": "temperature_spike", "P": "pressure_drop"}


def write_excel(path: Path, rows: list[Record] | pd.DataFrame) -> None:
    table = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    table.to_excel(path, index=False, engine="openpyxl")


def _date_range(start: datetime, end: datetime) -> str:
    return f"{start:%Y%m%d}_to_{end:%Y%m%d}"


def _make_values(run: SiteRun, measurement: Measurement, count: int) -> np.ndarray:
    if measurement.intermittent:
        values = np.zeros(count)
        taps = max(0, count // 96 + run.rng.randint(-2, 2))
        indexes = sorted(run.rng.sample(range(count), min(count, taps)))
        values[indexes] = run.np_rng.normal(measurement.mean, measurement.deviation, len(indexes))
    else:
        values = run.np_rng.normal(measurement.mean, measurement.deviation, count)
    return np.maximum(values, 0)


def _inject_anomaly(
    run: SiteRun, measurement: Measurement, channel: Record,
    timestamps: pd.DatetimeIndex, values: np.ndarray,
) -> None:
    index = run.rng.randint(0, len(values) - _INJECTED_SAMPLES)
    stop = index + _INJECTED_SAMPLES
    baseline = values[index:stop].copy()
    if measurement.code == "TE":
        amplitude = float(run.np_rng.uniform(100, 250))
    else:
        amplitude = -min(float(run.np_rng.uniform(20, 40)), float(baseline.min()))
    values[index:stop] += amplitude
    run.anomaly_truth.append({
        **channel,
        "event_id": run.event_id("ANM"),
        "kind": _ANOMALY_KINDS[measurement.code],
        "start_time": timestamps[index].isoformat(),
        "end_time": timestamps[stop - 1].isoformat(),
        "sample_count": _INJECTED_SAMPLES,
        "amplitude": amplitude,
        "baseline_values": baseline.tolist(),
    })


def write_telemetry(run: SiteRun, days: int = 7, interval_minutes: int = 15) -> None:
    kinds_by_area = {"YRD": "CRUSH", "RFL": "REF", "FUM": "GASCLN", "SRV": "BOILER"}
    end = run.as_of
    start = end - timedelta(days=days)
    date_range = _date_range(start, end)
    timestamps = pd.date_range(start, end, freq=f"{interval_minutes}min")

    for area in run.site.areas:
        if area == "MLT":
            run.equipment.extend(
                Equipment(run.equipment_tag(area, "EAF", number), "EAF")
                for number in range(1, run.site.furnace_count + 1)
            )
        elif area in kinds_by_area:
            kind = kinds_by_area[area]
            run.equipment.append(Equipment(run.equipment_tag(area, kind), kind))

    # Each site has a labelled temperature spike and pressure drop. Randomly
    # select among its eligible sensors and keep the other channels as controls.
    targets = {
        code: run.rng.choice([
            equipment.tag for equipment in run.equipment
            if any(measurement.code == code for measurement in _MEASUREMENTS[equipment.kind])
        ])
        for code in _ANOMALY_KINDS
    } if len(timestamps) >= _INJECTED_SAMPLES else {}

    for equipment in run.equipment:
        columns = {"timestamp": timestamps}
        sensor_tags = []
        latest = []
        name = f"{equipment.tag}-telemetry-{date_range}"
        csv_file = run.path("telemetry", f"{name}.csv")
        xlsx_file = csv_file.with_suffix(".xlsx")
        for measurement in _MEASUREMENTS[equipment.kind]:
            tag = sensor_tag(equipment.tag, measurement.code, measurement.index)
            values = _make_values(run, measurement, len(timestamps))
            if measurement.code in _ANOMALY_KINDS:
                channel = {
                    "plant_code": run.code, "equipment_tag": equipment.tag, "sensor_tag": tag,
                    "telemetry_path": csv_file.relative_to(run.root).as_posix(), "unit": measurement.unit,
                }
                run.scored_sensors.append(channel)
                if targets.get(measurement.code) == equipment.tag:
                    _inject_anomaly(run, measurement, channel, timestamps, values)
            columns[tag] = values
            columns[f"{tag}_unit"] = measurement.unit
            sensor_tags.append(tag)
            latest.append((tag, float(values[-1]), measurement.unit))
        run.latest_telemetry[equipment.tag] = latest
        table = pd.DataFrame(columns)
        table.to_csv(csv_file, index=False)
        write_excel(xlsx_file, table)
        description = f"Time series sensor data for {equipment.tag} ({equipment.name}). Tags: {', '.join(sensor_tags)}"
        for path in (csv_file, xlsx_file):
            run.add_file(path, description, date_range, tags=[equipment.tag])


def _alarms(run: SiteRun, start: datetime, days: int) -> list[Record]:
    alarm_types = (
        "High Temperature", "Low Pressure", "Power Fluctuation", "Equipment Offline",
        "High CO Level", "Low Flow", "Vibration High", "Leak Detected",
    )
    alarms = []
    for _ in range(run.rng.randint(120, 180)):
        tag = run.random_tag()
        kind = run.rng.choice(alarm_types)
        priority = run.rng.choice(("Low", "Medium", "High", "Critical"))
        acknowledged = priority != "Critical" and run.rng.choice((True, False))
        timestamp = start + timedelta(days=run.rng.randrange(days), seconds=run.rng.randint(0, 86400))
        alarms.append({
            "AlarmID": run.event_id("SIG"), "Timestamp": timestamp.strftime(TIME_FORMAT),
            "EquipmentTag": tag, "AlarmType": kind, "Priority": priority,
            "Message": f"{priority} priority: {kind} detected on {tag}.",
            "Acknowledged": acknowledged,
            "Resolved": acknowledged and run.rng.choice((True, False, False)),
            "TriggeredDowntimeID": None, "TriggeredMaintenanceID": None,
        })
    return alarms


def _downtime(run: SiteRun, start: datetime, days: int) -> list[Record]:
    reasons = (
        "Unplanned Maintenance", "Planned Maintenance", "Equipment Failure", "Operator Error",
        "No Raw Material", "Utility Outage", "Safety Stop",
    )
    events = []
    count = run.rng.randint(30, 50)
    possible_alarms = [
        row for row in run.alarms
        if row["Priority"] in ("High", "Critical") and not row["Resolved"] and run.rng.random() < 0.6
    ]
    linked_alarms = run.rng.sample(possible_alarms, min(count // 2, len(possible_alarms)))
    for index in range(count):
        event_id = run.event_id("INT")
        if index < len(linked_alarms):
            alarm = linked_alarms[index]
            alarm["TriggeredDowntimeID"] = event_id
            alarm_id = alarm["AlarmID"]
            tag = alarm["EquipmentTag"]
            reason = run.rng.choice(("Unplanned Maintenance", "Equipment Failure", "Safety Stop"))
            started = datetime.strptime(alarm["Timestamp"], TIME_FORMAT)
            started += timedelta(minutes=run.rng.randint(5, 60))
        else:
            alarm_id = None
            tag = run.random_tag()
            reason = run.rng.choice(reasons)
            started = start + timedelta(days=run.rng.randrange(days), hours=run.rng.randrange(24))
        duration = round(run.rng.uniform(4, 72) if reason.startswith("Planned") else run.rng.uniform(0.5, 24), 1)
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
    count = run.rng.randint(55, 85)
    alarms = [
        row for row in run.alarms
        if row["Priority"] != "Low" and not row["Resolved"] and run.rng.random() < 0.4
    ]
    downtime = [
        row for row in run.downtime
        if ("Maintenance" in row["Reason"] or "Failure" in row["Reason"]) and run.rng.random() < 0.7
    ]
    linked = run.rng.sample(alarms, min(count // 4, len(alarms)))
    linked.extend(run.rng.sample(downtime, min(count // 3, len(downtime))))
    run.rng.shuffle(linked)
    entries = []
    for index in range(count):
        work_order = run.event_id("SVC")
        alarm_id = downtime_id = None
        event = linked[index] if index < len(linked) else None
        if event is None:
            tag = run.random_tag()
            kind = run.rng.choice(("Preventive", "Predictive", "Corrective", "Improvement"))
            when = (start + timedelta(days=run.rng.randrange(days))).date()
            description = f"{kind} check/action on {tag.rsplit('-', 1)[-1]}."
        elif "AlarmID" in event:
            tag = event["EquipmentTag"]
            alarm_id = event["AlarmID"]
            kind = run.rng.choice(("Corrective", "Breakdown"))
            when = datetime.strptime(event["Timestamp"], TIME_FORMAT).date() + timedelta(days=run.rng.randint(0, 2))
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

        used = run.rng.choice(parts)
        entries.append({
            "MWO_ID": work_order, "Date": when.isoformat(), "EquipmentTag": tag, "MaintenanceType": kind,
            "Description": f"{run.rng.choice(actions)} performed. {description}",
            "Technician": run.rng.choice(technicians), "DurationHours": round(run.rng.uniform(2, 16) if kind == "Preventive" else run.rng.uniform(1, 8), 1),
            "PartsUsed": used, "Cost": round(run.rng.uniform(50, 2500) + (500 if used != "None" else 0), 2),
            "Status": "Completed", "TriggeringAlarmID": alarm_id, "RelatedDowntimeID": downtime_id,
        })
    return entries


def _batches(run: SiteRun, start: datetime, days: int) -> list[Record]:
    furnaces = [equipment.tag for equipment in run.equipment if equipment.kind == "EAF"]
    batches = []
    for _ in range(run.rng.randint(50, 70)):
        alloy = run.rng.choice(("FeMn-HC", "SiMn-Std", "FeMn-MC"))
        when = start + timedelta(days=run.rng.randrange(days))
        raw_material = {
            "ManganeseOre_kg": round(run.rng.uniform(8000, 12000)),
            "Coke_kg": round(run.rng.uniform(2000, 3000)),
            "Quartz_kg": round(run.rng.uniform(500, 1500)) if "SiMn" in alloy else 0,
            "FeScrap_kg": round(run.rng.uniform(1000, 2000)) if "FeMn" in alloy else 0,
            "Flux_CaO_kg": round(run.rng.uniform(200, 500)),
        }
        batches.append({
            "BatchID": run.event_id("LOT"), "Date": f"{when:%Y-%m-%d}",
            "AlloyType": alloy, "FurnaceTag": run.rng.choice(furnaces), **raw_material,
            "Energy_kWh": round(run.rng.uniform(25000, 40000) * run.rng.uniform(0.95, 1.05)),
            "TapWeight_tons": round(sum(raw_material.values()) * run.rng.uniform(0.5, 0.7) / 1000 * run.rng.uniform(0.9, 1.1), 2),
            "Mn_content_pct_Target": round(run.rng.uniform(65, 78), 1),
            "Si_content_pct_Target": round(run.rng.uniform(14, 20) if "SiMn" in alloy else run.rng.uniform(0.5, 1.5), 1),
            "C_content_pct_Target": round(run.rng.uniform(6, 7.5) if "HC" in alloy else run.rng.uniform(1, 2), 1),
            "Operator": run.rng.choice(ROLES),
        })
    return batches


def write_operations_ledger(run: SiteRun, days: int = 90) -> None:
    end = run.as_of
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
