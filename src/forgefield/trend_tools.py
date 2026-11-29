"""Analyze measurements using the files assigned to the current Trend Desk run."""

import re
from pathlib import Path

import pandas as pd
from plotly.graph_objects import Figure

from .timeseries import aggregate_means, aggregation_figure, load_csv
from .timeseries_analysis import (
    anomaly_figure,
    correlation_figure,
    correlations,
    decompose,
    decomposition_figure,
    isolation_forest,
    strong_pairs,
)
from .trend_store import (
    ACTIVE_MEASUREMENTS,
    DATASET_PROFILE,
    NO_DATA,
    TrendRun,
    save_measurements,
)

TREND_RUNS = Path("forgefield_runs") / "trends"
LEGACY_ACTIVE_CACHE = Path("itisa") / "data" / "current_timeseries_data.pkl"


def _read_active_measurements() -> pd.DataFrame:
    path = (TREND_RUNS / "cache" / ACTIVE_MEASUREMENTS).resolve()
    if path.is_file():
        return pd.read_pickle(path)
    if LEGACY_ACTIVE_CACHE.is_file():
        return pd.read_pickle(LEGACY_ACTIVE_CACHE)
    raise FileNotFoundError(NO_DATA)


class _DirectTrendFiles:
    """Retain the existing direct Python API, separate from app sessions."""

    def ingest(self, csv_path: str, time_field: str) -> tuple[dict, Path]:
        source = Path(csv_path)
        if not source.is_absolute() and not source.exists():
            cache_source = TREND_RUNS / "cache" / source
            previous_source = LEGACY_ACTIVE_CACHE.parent / source
            source = cache_source if cache_source.exists() or not previous_source.is_file() else previous_source
        cache = (TREND_RUNS / "cache" / ACTIVE_MEASUREMENTS).resolve()
        profile = (TREND_RUNS / "reports" / DATASET_PROFILE).resolve()
        return save_measurements(load_csv(source, time_field), source.name, cache, profile), profile

    def read(self) -> pd.DataFrame:
        return _read_active_measurements()

    def write_chart(self, figure: Figure, name: str) -> Path:
        path = (TREND_RUNS / "reports" / f"{name}.html").resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(path)
        return path


def _measurement_file_stem(column: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", column)


class TrendOperations:
    def __init__(self, files: TrendRun | _DirectTrendFiles):
        self.files = files

    def ingest_measurements(self, csv_path: str, time_field: str = "timestamp") -> str:
        """Load a CSV, sort it by time and save the active measurements and dataset profile.

        Args:
            csv_path: CSV path or the CSV alias supplied with the question.
            time_field: Name of the timestamp column. Defaults to "timestamp".

        Returns:
            The data shape, columns, time range, and output file paths, or an error.
        """
        try:
            summary, summary_path = self.files.ingest(csv_path, time_field)
        except Exception as error:
            return f"Error loading or processing data: {error}"

        rows, columns = summary["shape"]
        time_range = summary["time_range"]
        return (
            f"Successfully loaded and processed data from '{summary['source_file']}'.\n"
            f"Processed data saved to: {summary['processed_data_path']}\n"
            f"Data shape: {rows} rows, {columns} columns.\n"
            f"Time range: {time_range['start']} to {time_range['end']}.\n"
            f"Columns: {', '.join(summary['columns'])}.\n"
            f"A detailed summary has been saved to: {summary_path}"
        )

    def chart_period_average(self, interval: str = "D", measurements: list[str] | None = None) -> str:
        """Aggregate current numeric measurements by mean and save a plot with one subplot per column.

        Args:
            interval: Pandas frequency such as "D" for daily, "W" for weekly or "h" for hourly.
            measurements: Numeric column names. Omit to plot every numeric column.

        Returns:
            The output plot path or an error.
        """
        try:
            means = aggregate_means(self.files.read(), interval, measurements or None)
            figure = aggregation_figure(means, f"Measurement Averages by Period ({interval})")
            path = self.files.write_chart(figure, "period_averages")
        except Exception as error:
            return f"Error plotting aggregated time series: {error}"
        return f"Aggregated time series plot saved to: {path}"

    def chart_measurement_relationships(self, measurements: list[str] | None = None) -> str:
        """Calculate and plot a Pearson correlation matrix for the current numeric measurements.

        Args:
            measurements: Columns to consider. Omit to use all numeric columns.

        Returns:
            The output plot path and pairs with absolute correlation greater than 0.7, or an error.
        """
        try:
            matrix = correlations(self.files.read(), measurements)
            path = self.files.write_chart(correlation_figure(matrix), "measurement_relationships")
        except Exception as error:
            return f"Error plotting correlation matrix: {error}"

        pairs = strong_pairs(matrix)
        details = "\n".join(f"{left} and {right}: {value:.2f}" for left, right, value in pairs)
        return (
            f"Correlation matrix plot saved to: {path}\n"
            + (f"Strong correlations (abs(corr) > 0.7):\n{details}"
               if pairs else "No strong correlations (abs(corr) > 0.7) found.")
        )

    def flag_isolated_samples(
        self, measurement: str, expected_outlier_fraction: float = 0.05, tree_count: int = 100
    ) -> str:
        """Run Isolation Forest on a current measurement and save a plot with flagged points in red.

        Args:
            measurement: Numeric column to analyze.
            expected_outlier_fraction: Expected proportion of anomalies. Defaults to 0.05.
            tree_count: Number of trees. Defaults to 100.

        Returns:
            The count and percentage of anomalies and the output plot path, or an error.
        """
        try:
            result = isolation_forest(self.files.read(), measurement, expected_outlier_fraction, tree_count)
            path = self.files.write_chart(anomaly_figure(result), f"isolated_samples_{_measurement_file_stem(measurement)}")
        except Exception as error:
            return f"Error detecting anomalies with Isolation Forest for column '{measurement}': {error}"

        return (
            f"Isolation Forest anomaly detection for column '{measurement}':\n"
            f"Number of anomalies detected: {len(result.anomalies)}\n"
            f"Percentage of data considered anomalous: {result.percentage:.2f}%\n"
            f"Plot with anomalies highlighted saved to: {path}"
        )

    def split_seasonal_signal(
        self, measurement: str, combination: str = "additive", cycle_length: int | None = None
    ) -> str:
        """Decompose a current measurement into observed, trend, seasonal and residual series.

        Args:
            measurement: Numeric column to decompose.
            combination: Either "additive" or "multiplicative". Defaults to "additive".
            cycle_length: Observations per cycle. Omit to infer a common period from the data frequency.

        Returns:
            Trend and seasonal strength and the output plot path, or an error.
        """
        try:
            result = decompose(self.files.read(), measurement, combination, cycle_length)
            path = self.files.write_chart(
                decomposition_figure(result), f"seasonal_components_{_measurement_file_stem(measurement)}"
            )
        except Exception as error:
            return f"Error during seasonal decomposition for column '{measurement}': {error}"

        trend = f"{result.trend_strength:.2f}" if result.trend_strength is not None else "N/A"
        seasonal = f"{result.seasonal_strength:.2f}" if result.seasonal_strength is not None else "N/A"
        return (
            f"Seasonal decomposition for column '{measurement}' (Model: {combination}, Period: {result.period}):\n"
            f"Trend component strength: {trend}\n"
            f"Seasonal component strength: {seasonal}\n"
            f"Decomposition plot saved to: {path}"
        )


def ingest_measurements(csv_path: str, time_field: str = "timestamp") -> str:
    """Load and describe measurements for standalone Python callers."""
    return TrendOperations(_DirectTrendFiles()).ingest_measurements(csv_path, time_field)


def chart_period_average(interval: str = "D", measurements: list[str] | None = None) -> str:
    """Write one period-average plot for the current standalone dataset."""
    return TrendOperations(_DirectTrendFiles()).chart_period_average(interval, measurements)


def chart_measurement_relationships(measurements: list[str] | None = None) -> str:
    """Write a Pearson plot for the current standalone dataset."""
    return TrendOperations(_DirectTrendFiles()).chart_measurement_relationships(measurements)


def flag_isolated_samples(
    measurement: str, expected_outlier_fraction: float = 0.05, tree_count: int = 100
) -> str:
    """Write the isolation forest result for a standalone measurement."""
    return TrendOperations(_DirectTrendFiles()).flag_isolated_samples(measurement, expected_outlier_fraction, tree_count)


def split_seasonal_signal(
    measurement: str, combination: str = "additive", cycle_length: int | None = None
) -> str:
    """Write a seasonal decomposition plot for a standalone measurement."""
    return TrendOperations(_DirectTrendFiles()).split_seasonal_signal(measurement, combination, cycle_length)
