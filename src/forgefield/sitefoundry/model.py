from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import blake2b
from pathlib import Path
from random import Random
from typing import Any

from numpy.random import Generator, default_rng


@dataclass(frozen=True)
class Site:
    code: str
    name: str
    furnace_count: int
    areas: dict[str, str]


AREA_NAMES = {
    "YRD": "Feed Yard",
    "MLT": "Melt Shop",
    "RFL": "Refining Line",
    "POUR": "Pouring and Casting",
    "FUM": "Fume Treatment",
    "SRV": "Site Utilities",
    "RES": "Residual Materials",
    "QA": "Assay Lab",
    "WRK": "Maintenance Shop",
    "STO": "Materials Storage",
}

SITES = {
    code: Site(code, name, furnaces, {area: AREA_NAMES[area] for area in areas.split()})
    for code, name, furnaces, areas in (
        ("RVM", "Rivermere Works", 2, "YRD MLT RFL POUR FUM SRV QA WRK STO"),
        ("RGH", "Ridgehaven Works", 2, "YRD MLT RFL FUM SRV QA WRK"),
        ("BXC", "Baycross Works", 1, "YRD MLT FUM SRV RES QA WRK"),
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

EQUIPMENT_NAMES = {
    "EAF": "EAF", "CRUSH": "Crusher", "REF": "Refinery",
    "BOILER": "Boiler", "GASCLN": "Gas Cleaner",
}


@dataclass(frozen=True)
class Equipment:
    tag: str
    kind: str

    @property
    def name(self) -> str:
        return EQUIPMENT_NAMES[self.kind]


@dataclass
class SiteRun:
    site: Site
    root: Path
    inventory: list[Record]
    seed: int
    as_of: datetime
    rng: Random = field(init=False)
    np_rng: Generator = field(init=False)
    equipment: list[Equipment] = field(default_factory=list)
    alarms: list[Record] = field(default_factory=list)
    downtime: list[Record] = field(default_factory=list)
    maintenance: list[Record] = field(default_factory=list)
    batches: list[Record] = field(default_factory=list)
    incidents: list[Record] = field(default_factory=list)
    anomaly_truth: list[Record] = field(default_factory=list)
    scored_sensors: list[Record] = field(default_factory=list)
    latest_telemetry: dict[str, list[tuple[str, float, str]]] = field(default_factory=dict)
    _id_sequences: Counter[str] = field(default_factory=Counter)
    _used_ids: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        namespace = f"{self.seed}:{self.code}".encode()
        self.rng = Random(int.from_bytes(blake2b(namespace, person=b"foundry-python").digest()))
        self.np_rng = default_rng(int.from_bytes(blake2b(namespace, person=b"foundry-numpy").digest()))

    @property
    def code(self) -> str:
        return self.site.code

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
        while True:
            self._id_sequences[prefix] += 1
            source = f"{self.seed}:{self.as_of.isoformat()}:{self.code}:{prefix}:{self._id_sequences[prefix]}"
            suffix = blake2b(source.encode(), digest_size=4, person=b"foundry-id").hexdigest().upper()
            identifier = f"{prefix}-{self.code}-{suffix}"
            if identifier not in self._used_ids:
                self._used_ids.add(identifier)
                return identifier

    def random_tag(self) -> str:
        return self.rng.choice(self.equipment).tag


def sensor_tag(equipment_tag: str, key: str, index: int = 1) -> str:
    return f"{equipment_tag}-{key}-{index:03d}"


def present_values(rows: list[Record], key: str) -> list[str]:
    return list(dict.fromkeys(row[key] for row in rows if row.get(key)))


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
