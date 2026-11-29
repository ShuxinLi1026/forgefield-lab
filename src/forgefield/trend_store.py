"""Keep Trend Desk input snapshots and reports under their owning session."""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pandas as pd
from plotly.graph_objects import Figure

from .timeseries import load_csv, summarize

ACTIVE_MEASUREMENTS = "active_measurements.pkl"
DATASET_PROFILE = "dataset_profile.json"
UPLOAD_ALIAS = "uploaded_measurements.csv"
ACTIVE_ALIAS = "active_measurements.csv"
NO_DATA = "No active measurements found. Please load data first using 'ingest_measurements'."


def save_measurements(frame: pd.DataFrame, source_name: str, cache: Path, profile: Path) -> dict:
    summary = {"source_file": source_name, "processed_data_path": str(cache), **summarize(frame)}
    serialized = json.dumps(summary, indent=4, ensure_ascii=False, allow_nan=False) + "\n"
    cache.parent.mkdir(parents=True, exist_ok=True)
    profile.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    profile.write_text(serialized, encoding="utf-8")
    return summary


@dataclass(frozen=True)
class CsvSnapshot:
    path: Path
    name: str


class TrendSession:
    """The datasets visible to one browser or one headless invocation."""

    def __init__(self, root: Path, *, web: bool):
        self.root = root.resolve()
        self.web = web
        self.id = uuid4().hex
        self.directory = self.root / "sessions" / ("web" if web else "cli") / self.id
        self.pending: CsvSnapshot | None = None
        self.active: CsvSnapshot | None = None

    def stage_upload(self, source: str | None) -> None:
        if source is None:
            self.pending = None
            return
        path = Path(source).resolve()
        if path.is_relative_to(self.root / "sessions"):
            raise ValueError("Upload an original CSV outside Trend Desk session storage.")
        if path.suffix.lower() != ".csv" or not path.is_file():
            raise ValueError("Select a CSV file to upload.")
        snapshot = self.directory / "uploads" / uuid4().hex / "source.csv"
        snapshot.parent.mkdir(parents=True)
        try:
            shutil.copyfile(path, snapshot)
        except BaseException:
            shutil.rmtree(snapshot.parent, ignore_errors=True)
            raise
        self.pending = CsvSnapshot(snapshot, path.name)

    def start_run(self) -> "TrendRun":
        return TrendRun(self)


class TrendRun:
    """Resolve inputs and write chart paths for a single question."""

    def __init__(self, session: TrendSession):
        self.session = session
        self.pending_upload = session.pending
        self.id = uuid4().hex

    def _source_for(self, csv_path: str) -> CsvSnapshot:
        if self.session.web:
            expected = self.pending_upload or self.session.active
            alias = UPLOAD_ALIAS if self.pending_upload else ACTIVE_ALIAS
            if expected and csv_path in {alias, expected.name}:
                return expected
            raise ValueError("Only a CSV uploaded in this browser session can be loaded.")

        if self.session.active and csv_path == ACTIVE_ALIAS:
            return self.session.active
        path = Path(csv_path).expanduser().resolve()
        if path.is_relative_to(self.session.root / "sessions"):
            raise ValueError("Choose an original CSV outside Trend Desk session storage.")
        if path.suffix.lower() != ".csv":
            raise ValueError("Supply a CSV file for analysis.")
        return CsvSnapshot(path, path.name)

    def ingest(self, csv_path: str, time_field: str) -> tuple[dict, Path]:
        original = self._source_for(csv_path)
        directory = self.session.directory / "datasets" / uuid4().hex
        dataset = CsvSnapshot(directory / "source.csv", original.name)
        directory.mkdir(parents=True)
        try:
            shutil.copyfile(original.path, dataset.path)
            frame = load_csv(dataset.path, time_field)
            profile = directory / DATASET_PROFILE
            summary = save_measurements(frame, dataset.name, directory / ACTIVE_MEASUREMENTS, profile)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise

        self.session.active = dataset
        if original == self.session.pending:
            self.session.pending = None
        return summary, profile

    def _current_dataset(self) -> CsvSnapshot:
        if self.session.pending is not None:
            raise ValueError("Load the newly uploaded CSV successfully before analyzing it.")
        if self.session.active is None:
            raise FileNotFoundError(NO_DATA)
        return self.session.active

    def read(self) -> pd.DataFrame:
        return pd.read_pickle(self._current_dataset().path.parent / ACTIVE_MEASUREMENTS)

    def write_chart(self, figure: Figure, name: str) -> Path:
        directory = self._current_dataset().path.parent / "runs" / self.id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.html"
        counter = 2
        while path.exists():
            path = directory / f"{name}-{counter}.html"
            counter += 1
        temporary = path.with_suffix(".html.tmp")
        try:
            figure.write_html(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path
