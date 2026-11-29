"""ForgeField Site Foundry simulates telemetry and records for fictional works."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .model import SITES, Record, SiteRun, write_json


DEFAULT_DESTINATION = "foundry_runs"
MANIFEST_FILENAME = "site_manifest.json"


def simulate_sites(
    destination: str | Path = DEFAULT_DESTINATION, site_codes: Sequence[str] | None = None,
) -> Path:
    """Simulate the selected sites and return the path to their manifest."""
    from .records import write_operations_ledger, write_telemetry
    from .reports import (
        write_assay_certificates,
        write_emissions_digests,
        write_event_reviews,
        write_incident_files,
        write_production_digest,
        write_work_instructions,
    )
    from .visuals import write_site_views

    sites = [SITES[code] for code in dict.fromkeys(site_codes or SITES)]
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    inventory: list[Record] = []
    for site in sites:
        print(f"Simulating {site.name} ({site.code})", flush=True)
        run = SiteRun(site, root, inventory)
        write_telemetry(run)
        write_operations_ledger(run)
        write_assay_certificates(run)
        write_production_digest(run)
        write_emissions_digests(run)
        write_site_views(run)
        write_incident_files(run)
        write_work_instructions(run)
        write_event_reviews(run)

    manifest = root / MANIFEST_FILENAME
    write_json(manifest, sorted(inventory, key=lambda record: record["file_path"]))
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forgefield-simulate", description=__doc__)
    parser.add_argument("--destination", default=DEFAULT_DESTINATION, help="Directory for simulated materials")
    parser.add_argument("--site", choices=SITES, action="append", help="Site code (default: all sites)")
    args = parser.parse_args(argv)
    path = simulate_sites(args.destination, args.site)
    print(f"Site manifest: {path}")
    return 0
