"""Read timestamped measurements and calculate a mean for each calendar day."""

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def load_csv(path: str | Path, time_column: str = "timestamp") -> pd.DataFrame:
    """Return the measurements indexed by timestamp, sorted oldest first."""
    frame = pd.read_csv(path, dtype={time_column: "string"})
    if time_column not in frame:
        raise ValueError(f"Time column {time_column!r} not found. Available columns: {', '.join(frame.columns)}")
    if frame.empty:
        raise ValueError("The CSV contains headers but no measurements.")

    raw_times = frame.pop(time_column)
    times = pd.to_datetime(raw_times, format="mixed", errors="coerce")
    invalid = times.isna()
    if invalid.any():
        rows = ", ".join(str(i + 1) for i in times.index[invalid][:5])
        raise ValueError(f"Invalid or missing timestamp in {time_column!r} at data row(s) {rows} (first data row is 1).")
    if not pd.api.types.is_datetime64_any_dtype(times):
        raise ValueError(f"Use one timezone or UTC throughout {time_column!r} so calendar days can be identified.")

    frame.index = pd.DatetimeIndex(times, name=time_column)
    return frame.sort_index(kind="stable")


def summarize(frame: pd.DataFrame) -> dict:
    """Describe all loaded measurements, independent of the columns selected for plotting."""
    stats = json.loads(frame.describe().to_json(double_precision=15)) if len(frame.columns) else {}
    return {
        "shape": list(frame.shape),
        "columns": frame.columns.tolist(),
        "time_range": {
            "start": frame.index.min().isoformat() if len(frame) else None,
            "end": frame.index.max().isoformat() if len(frame) else None,
        },
        "missing_values_per_column": frame.isna().sum().to_dict(),
        "basic_stats_sample": stats,
    }


def aggregate_means(
    frame: pd.DataFrame, frequency: str = "D", columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Average the selected numeric measurements per period."""
    operation = "daily means" if frequency == "D" else "mean aggregation"
    numeric = frame.select_dtypes(include="number")
    if columns is not None:
        unknown = [name for name in columns if name not in frame]
        if unknown:
            raise ValueError(f"Unknown columns: {', '.join(unknown)}. Available columns: {', '.join(frame.columns)}")
        nonnumeric = [name for name in columns if name not in numeric]
        if nonnumeric:
            raise ValueError(f"Select numeric columns to compute {operation}: {', '.join(nonnumeric)}")
        if len(columns) != len(set(columns)):
            raise ValueError("Select each column only once.")
        numeric = numeric[list(columns)]
    if not len(numeric.columns):
        raise ValueError(f"No numeric columns are available for {operation}.")
    return numeric.resample(frequency).mean()


def daily_means(frame: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Average the selected numeric columns per day, ignoring missing measurements."""
    return aggregate_means(frame, "D", columns)


def aggregation_figure(means: pd.DataFrame, title: str) -> go.Figure:
    """Make one Plotly subplot for each aggregated measurement."""
    figure = make_subplots(
        rows=len(means.columns),
        cols=1,
        shared_xaxes=True,
        subplot_titles=means.columns.tolist(),
        vertical_spacing=min(0.08, 0.5 / len(means.columns)),
    )
    for row, name in enumerate(means.columns, start=1):
        trace = go.Scatter(x=means.index, y=means[name], name=name, mode="lines+markers")
        figure.add_trace(trace, row=row, col=1)
    figure.update_layout(title_text=title, height=300 * len(means.columns))
    return figure


def write_daily_plot(means: pd.DataFrame, path: str | Path) -> None:
    """Save the daily plot with Plotly bundled for offline viewing."""
    aggregation_figure(means, "Daily mean by measurement").write_html(path)
