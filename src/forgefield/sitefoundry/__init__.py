"""ForgeField Site Foundry simulates telemetry and records for fictional works."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from secrets import randbits

from .model import SITES, Record, SiteRun, write_json


DEFAULT_DESTINATION = "foundry_runs"
MANIFEST_FILENAME = "site_manifest.json"
RUN_FILENAME = "foundry_run.json"
TRUTH_FILENAME = "anomaly_truth.json"
EVALUATION_FILENAME = "anomaly_evaluation.json"


def simulate_sites(
    destination: str | Path = DEFAULT_DESTINATION, site_codes: Sequence[str] | None = None,
    *, seed: int | None = None, as_of: datetime | None = None, evaluate_anomalies: bool = False,
) -> Path:
    """Simulate the selected sites and return the path to their manifest."""
    from .artifacts import stamp_office_file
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

    if evaluate_anomalies:
        try:
            from .evaluation import score_anomalies
        except ModuleNotFoundError as error:
            if error.name not in ("sklearn", "statsmodels"):
                raise
            raise RuntimeError("Anomaly evaluation requires the trends extra.") from error

    sites = [SITES[code] for code in dict.fromkeys(site_codes or SITES)]
    reference_time = datetime.now() if as_of is None else as_of
    if reference_time.utcoffset() is not None:
        reference_time = reference_time.astimezone(timezone.utc).replace(tzinfo=None)
    effective_seed = randbits(64) if seed is None else seed
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    inventory: list[Record] = []
    truth: list[Record] = []
    channels: list[Record] = []
    for site in sites:
        print(f"Simulating {site.name} ({site.code})", flush=True)
        run = SiteRun(site, root, inventory, effective_seed, reference_time)
        write_telemetry(run)
        write_operations_ledger(run)
        write_assay_certificates(run)
        write_production_digest(run)
        write_emissions_digests(run)
        write_site_views(run)
        write_incident_files(run)
        write_work_instructions(run)
        write_event_reviews(run)
        truth.extend(run.anomaly_truth)
        channels.extend(run.scored_sensors)

    manifest = root / MANIFEST_FILENAME
    inventory.sort(key=lambda record: record["file_path"])
    for entry in inventory:
        if entry["file_format"] in ("XLSX", "DOCX", "PPTX"):
            stamp_office_file(root / entry["file_path"], reference_time)
    write_json(manifest, inventory)
    channels.sort(key=lambda entry: (entry["telemetry_path"], entry["sensor_tag"]))
    truth.sort(key=lambda event: (event["telemetry_path"], event["sensor_tag"], event["start_time"]))
    write_json(root / TRUTH_FILENAME, {"schema_version": 1, "window_bounds": "inclusive", "anomalies": truth})
    if evaluate_anomalies:
        write_json(root / EVALUATION_FILENAME, score_anomalies(root, channels, truth))
    write_json(root / RUN_FILENAME, {
        "schema_version": 1,
        "seed": effective_seed,
        "as_of": reference_time.isoformat(),
        "site_codes": [site.code for site in sites],
        "manifest": MANIFEST_FILENAME,
        "anomaly_truth": TRUTH_FILENAME,
        "anomaly_evaluation": EVALUATION_FILENAME if evaluate_anomalies else None,
    })
    return manifest


def _reference_datetime(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use an ISO 8601 datetime, e.g. 2026-11-29T12:00:00.") from error


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forgefield-simulate", description=__doc__)
    parser.add_argument("--destination", default=DEFAULT_DESTINATION, help="Directory for simulated materials")
    parser.add_argument("--site", choices=SITES, action="append", help="Site code (default: all sites)")
    parser.add_argument("--seed", type=int, help="Seed for repeatable synthetic data")
    parser.add_argument("--as-of", type=_reference_datetime, help="Reference datetime in ISO 8601")
    parser.add_argument("--evaluate-anomalies", action="store_true", help="Score Isolation Forest against the labelled anomalies")
    args = parser.parse_args(argv)
    try:
        path = simulate_sites(
            args.destination, args.site, seed=args.seed, as_of=args.as_of, evaluate_anomalies=args.evaluate_anomalies,
        )
    except RuntimeError as error:
        parser.error(str(error))
    print(f"Site manifest: {path}")
    return 0
