"""Generate synthetic industrial data in the reference project's file formats."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .model import PLANTS, PlantRun, Record, write_json


DEFAULT_OUTPUT = "manganese_alloys_plant_data"


def generate_dataset(
    output_dir: str | Path = DEFAULT_OUTPUT, plant_codes: Sequence[str] | None = None,
) -> Path:
    """Generate the selected plants and return the path to their inventory."""
    from .records import generate_logs, generate_sensor_data
    from .reports import (
        generate_environmental_reports,
        generate_lab_reports,
        generate_production_report,
        generate_rca_reports,
        generate_safety_incidents,
        generate_sops,
    )
    from .visuals import generate_visuals

    plants = [PLANTS[code] for code in dict.fromkeys(plant_codes or PLANTS)]
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    inventory: list[Record] = []
    for plant in plants:
        print(f"Generating {plant.name} ({plant.code})", flush=True)
        run = PlantRun(plant, root, inventory)
        generate_sensor_data(run)
        generate_logs(run)
        generate_lab_reports(run)
        generate_production_report(run)
        generate_environmental_reports(run)
        generate_visuals(run)
        generate_safety_incidents(run)
        generate_sops(run)
        generate_rca_reports(run)

    inventory_path = root / "metadata_inventory.json"
    write_json(inventory_path, sorted(inventory, key=lambda record: record["file_path"]))
    return inventory_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, help="Directory for generated materials")
    parser.add_argument("--plant", choices=PLANTS, action="append", help="Plant code (default: all plants)")
    args = parser.parse_args(argv)
    path = generate_dataset(args.output_dir, args.plant)
    print(f"Metadata inventory: {path}")
    return 0
