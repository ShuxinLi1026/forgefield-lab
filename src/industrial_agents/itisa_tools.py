"""Expose the five ITISA operations and persist the current dataset and figures."""

import json
import re
from pathlib import Path

import pandas as pd
from plotly.graph_objects import Figure

from .timeseries import aggregate_means, aggregation_figure, load_csv, summarize
from .timeseries_analysis import (
    anomaly_figure,
    correlation_figure,
    correlations,
    decompose,
    decomposition_figure,
    isolation_forest,
    strong_pairs,
)

# The reference keeps one current dataset for the CLI and every web session.
ITISA_ROOT = Path("itisa")
CURRENT_DATA = "current_timeseries_data.pkl"
CURRENT_SUMMARY = "current_data_summary.json"


def _processed_data_path() -> Path:
    return (ITISA_ROOT / "data" / CURRENT_DATA).resolve()


def _load_current_data() -> pd.DataFrame:
    path = _processed_data_path()
    if not path.exists():
        raise FileNotFoundError("No processed data found. Please load data first using 'load_and_describe_data'.")
    return pd.read_pickle(path)


def _results_path(name: str) -> Path:
    path = (ITISA_ROOT / "results" / name).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_figure(figure: Figure, name: str) -> Path:
    path = _results_path(f"{name}.html")
    figure.write_html(path)
    return path


def _filename_column(column: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", column)


def load_and_describe_data(file_path: str, datetime_column: str = "timestamp") -> str:
    """Load a CSV, sort it by time and save the current dataset and its descriptive summary.

    Args:
        file_path: CSV path, absolute or relative to the current directory or ITISA data directory.
        datetime_column: Name of the timestamp column. Defaults to "timestamp".

    Returns:
        The data shape, columns, time range, and output file paths, or an error.
    """
    try:
        source = Path(file_path)
        if not source.is_absolute() and not source.exists():
            source = ITISA_ROOT / "data" / source
        frame = load_csv(source, datetime_column)
        processed = _processed_data_path()
        summary = {"source_file": source.name, "processed_data_path": str(processed), **summarize(frame)}
        summary_json = json.dumps(summary, indent=4, ensure_ascii=False, allow_nan=False) + "\n"
        summary_path = _results_path(CURRENT_SUMMARY)
        processed.parent.mkdir(parents=True, exist_ok=True)
        frame.to_pickle(processed)
        summary_path.write_text(summary_json, encoding="utf-8")
    except Exception as error:
        return f"Error loading or processing data: {error}"

    time_range = summary["time_range"]
    return (
        f"Successfully loaded and processed data from '{source.name}'.\n"
        f"Processed data saved to: {processed}\n"
        f"Data shape: {frame.shape[0]} rows, {frame.shape[1]} columns.\n"
        f"Time range: {time_range['start']} to {time_range['end']}.\n"
        f"Columns: {', '.join(frame.columns)}.\n"
        f"A detailed summary has been saved to: {summary_path}"
    )


def plot_aggregated_time_series(aggregation_rule: str = "D", columns: list[str] | None = None) -> str:
    """Aggregate current numeric measurements by mean and save a plot with one subplot per column.

    Args:
        aggregation_rule: Pandas frequency such as "D" for daily, "W" for weekly or "h" for hourly.
        columns: Numeric column names. Omit to plot every numeric column.

    Returns:
        The output plot path or an error.
    """
    try:
        frame = _load_current_data()
        means = aggregate_means(frame, aggregation_rule, columns or None)
        figure = aggregation_figure(means, f"Aggregated Time Series ({aggregation_rule})")
        path = _write_figure(figure, "aggregated_time_series_plot")
    except Exception as error:
        return f"Error plotting aggregated time series: {error}"
    return f"Aggregated time series plot saved to: {path}"


def plot_correlation_matrix(columns: list[str] | None = None) -> str:
    """Calculate and plot a Pearson correlation matrix for the current numeric measurements.

    Args:
        columns: Columns to consider. Omit to use all numeric columns.

    Returns:
        The output plot path and pairs with absolute correlation greater than 0.7, or an error.
    """
    try:
        matrix = correlations(_load_current_data(), columns)
        path = _write_figure(correlation_figure(matrix), "correlation_matrix_plot")
    except Exception as error:
        return f"Error plotting correlation matrix: {error}"

    pairs = strong_pairs(matrix)
    details = "\n".join(f"{left} and {right}: {value:.2f}" for left, right, value in pairs)
    return (
        f"Correlation matrix plot saved to: {path}\n"
        + (f"Strong correlations (abs(corr) > 0.7):\n{details}"
           if pairs else "No strong correlations (abs(corr) > 0.7) found.")
    )


def detect_anomalies_iforest_and_plot(
    column_name: str, contamination: float = 0.05, n_estimators: int = 100
) -> str:
    """Run Isolation Forest on a current measurement and save a plot with flagged points in red.

    Args:
        column_name: Numeric column to analyze.
        contamination: Expected proportion of anomalies. Defaults to 0.05.
        n_estimators: Number of trees. Defaults to 100.

    Returns:
        The count and percentage of anomalies and the output plot path, or an error.
    """
    try:
        result = isolation_forest(_load_current_data(), column_name, contamination, n_estimators)
        path = _write_figure(anomaly_figure(result), f"iforest_anomalies_{_filename_column(column_name)}")
    except Exception as error:
        return f"Error detecting anomalies with Isolation Forest for column '{column_name}': {error}"

    return (
        f"Isolation Forest anomaly detection for column '{column_name}':\n"
        f"Number of anomalies detected: {len(result.anomalies)}\n"
        f"Percentage of data considered anomalous: {result.percentage:.2f}%\n"
        f"Plot with anomalies highlighted saved to: {path}"
    )


def get_trend_seasonality_summary(
    column_name: str, model_type: str = "additive", period: int | None = None
) -> str:
    """Decompose a current measurement into observed, trend, seasonal and residual series.

    Args:
        column_name: Numeric column to decompose.
        model_type: Either "additive" or "multiplicative". Defaults to "additive".
        period: Observations per cycle. Omit to infer a common period from the data frequency.

    Returns:
        Trend and seasonal strength and the output plot path, or an error.
    """
    try:
        result = decompose(_load_current_data(), column_name, model_type, period)
        path = _write_figure(decomposition_figure(result), f"seasonal_decomposition_{_filename_column(column_name)}")
    except Exception as error:
        return f"Error during seasonal decomposition for column '{column_name}': {error}"

    trend = f"{result.trend_strength:.2f}" if result.trend_strength is not None else "N/A"
    seasonal = f"{result.seasonal_strength:.2f}" if result.seasonal_strength is not None else "N/A"
    return (
        f"Seasonal decomposition for column '{column_name}' (Model: {model_type}, Period: {result.period}):\n"
        f"Trend component strength: {trend}\n"
        f"Seasonal component strength: {seasonal}\n"
        f"Decomposition plot saved to: {path}"
    )
