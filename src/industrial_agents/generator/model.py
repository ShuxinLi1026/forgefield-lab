from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class Plant:
    code: str
    location: str
    furnace_count: int
    areas: dict[str, str]

    @property
    def name(self) -> str:
        return f"Eramet Norway {self.location}"


_AREA_NAMES = {
    "RMH": "Raw Material Handling",
    "SMT": "Smelting",
    "REF": "Refining",
    "CST": "Casting",
    "CLN": "Gas Cleaning",
    "UTR": "Utilities & Recovery",
    "SLG": "Slag Processing",
    "LAB": "Laboratory",
    "MNT": "Maintenance Workshop",
    "WHS": "Warehouse",
}

PLANTS = {
    code: Plant(code, location, furnaces, {area: _AREA_NAMES[area] for area in areas.split()})
    for code, location, furnaces, areas in (
        ("ENP", "Porsgrunn", 2, "RMH SMT REF CST CLN UTR LAB MNT WHS"),
        ("ENS", "Sauda", 2, "RMH SMT REF CLN UTR LAB MNT"),
        ("ENK", "Kvinesdal", 1, "RMH SMT CLN UTR SLG LAB MNT"),
    )
}
ROLES = (
    "Furnace Operator", "Refinery Operator", "Crusher Operator", "Maintenance Technician",
    "Electrician", "Lab Analyst", "Shift Supervisor", "Safety Officer", "Logistics Coordinator",
)
HAZARDS = (
    "Molten metal splash", "High temperature exposure", "Gas exposure (CO)", "Dust inhalation",
    "Slips/Trips/Falls", "Moving machinery", "Electrical shock", "Falling objects", "Chemical handling",
)

Record = dict[str, Any]


@dataclass(frozen=True)
class Equipment:
    tag: str
    kind: str


@dataclass
class PlantRun:
    plant: Plant
    root: Path
    inventory: list[Record]
    equipment: list[Equipment] = field(default_factory=list)
    alarms: list[Record] = field(default_factory=list)
    downtime: list[Record] = field(default_factory=list)
    maintenance: list[Record] = field(default_factory=list)
    batches: list[Record] = field(default_factory=list)
    incidents: list[str] = field(default_factory=list)

    @property
    def code(self) -> str:
        return self.plant.code

    def path(self, folder: str, filename: str) -> Path:
        location = self.root / self.code / folder
        location.mkdir(parents=True, exist_ok=True)
        return location / filename

    def add_file(
        self,
        path: Path,
        description: str,
        date_range: str,
        *,
        tags: list[str] | None = None,
        links: dict[str, list[str]] | None = None,
        category: str | None = None,
    ) -> None:
        self.inventory.append({
            "file_path": path.relative_to(self.root).as_posix(),
            "plant_code": self.code,
            "category": category or path.parent.name,
            "file_format": path.suffix[1:].upper(),
            "description": description,
            "date_range": date_range,
            "equipment_tags": tags or [],
            "linked_ids": links or {},
        })

    def equipment_tag(self, area: str, prefix: str, number: int = 1) -> str:
        return f"{self.code}-{area}-{prefix}{number}"

    def event_id(self, prefix: str) -> str:
        return f"{prefix}-{self.code}-{uuid4().hex[:8].upper()}"

    def random_tag(self) -> str:
        return random.choice(self.equipment).tag


def sensor_tag(equipment_tag: str, key: str, index: int = 1) -> str:
    return f"{equipment_tag}-{key}-{index:03d}"


def present_values(rows: list[Record], key: str) -> list[str]:
    return list(dict.fromkeys(row[key] for row in rows if row.get(key)))


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
