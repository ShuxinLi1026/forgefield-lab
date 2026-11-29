"""Numerical analysis and Plotly figures for ForgeField Trend Desk."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pandas.tseries.frequencies import to_offset
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.seasonal import seasonal_decompose


def correlations(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Calculate a Pearson matrix for at least two numeric columns."""
    selected = frame[columns] if columns else frame
    numeric = selected.select_dtypes(include="number")
    if not numeric.columns.is_unique:
        raise ValueError("Select each column only once.")
    if numeric.shape[1] < 2:
        raise ValueError("Need at least two numeric columns to calculate correlation.")
    return numeric.corr(method="pearson")


def strong_pairs(matrix: pd.DataFrame) -> list[tuple[str, str, float]]:
    """Return each pair with absolute correlation strictly greater than 0.7."""
    return [
        (left, right, matrix.loc[left, right])
        for left, right in combinations(matrix.columns, 2)
        if abs(matrix.loc[left, right]) > 0.7
    ]


def correlation_figure(matrix: pd.DataFrame) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=matrix.columns,
            y=matrix.index,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=matrix.round(2).to_numpy(),
            texttemplate="%{text:.2f}",
            hoverongaps=False,
        )
    )
    figure.update_layout(title_text="Correlation Matrix")
    return figure


def _valid_numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        raise ValueError(f"Column '{column}' not found. Available columns: {', '.join(frame.columns)}")
    if not pd.api.types.is_numeric_dtype(frame[column]):
        raise ValueError(f"Column '{column}' is not numeric.")
    values = frame[column].dropna()
    if values.empty:
        raise ValueError(f"Column '{column}' has no valid data after dropping NaNs.")
    return values


@dataclass(frozen=True)
class AnomalyDetection:
    observed: pd.Series
    anomalies: pd.Series

    @property
    def percentage(self) -> float:
        return 100 * len(self.anomalies) / len(self.observed)


def isolation_forest(
    frame: pd.DataFrame, column: str, contamination: float = 0.05, n_estimators: int = 100
) -> AnomalyDetection:
    """Mark valid measurements using a repeatable Isolation Forest."""
    observed = _valid_numeric_series(frame, column)
    model = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=42)
    predictions = model.fit_predict(observed.to_frame())
    return AnomalyDetection(observed, observed[predictions == -1])


def anomaly_figure(result: AnomalyDetection) -> go.Figure:
    figure = go.Figure([
        go.Scatter(x=result.observed.index, y=result.observed, name="Normal Data", mode="lines"),
        go.Scatter(
            x=result.anomalies.index,
            y=result.anomalies,
            name="Anomaly",
            mode="markers",
            marker={"color": "red", "size": 8},
        ),
    ])
    figure.update_layout(
        title_text=f"Anomaly Detection for '{result.observed.name}' using Isolation Forest",
        xaxis_title="Time",
        yaxis_title="Value",
    )
    return figure


def _infer_period(index: pd.DatetimeIndex) -> int:
    frequency = pd.infer_freq(index) if len(index) >= 3 else None
    if frequency is None:
        raise ValueError("Could not infer data frequency. Please specify a 'period' for decomposition.")
    offset = to_offset(frequency)
    rule = offset.rule_code
    periods = {"h": 24, "D": 7, "B": 5, "ME": 12, "MS": 12}
    if rule in periods:
        return periods[rule]
    if rule.startswith("W-") and offset.n <= 52:
        return 52 // offset.n
    raise ValueError(f"Could not automatically infer a common period for frequency '{frequency}'. Specify a 'period'.")


@dataclass(frozen=True)
class Decomposition:
    components: pd.DataFrame
    column: str
    period: int
    trend_strength: float | None
    seasonal_strength: float | None


def _component_strength(residual: pd.Series, component: pd.Series) -> float | None:
    combined = (component + residual).dropna()
    residual = residual.dropna()
    if len(residual) <= 1 or len(combined) <= 1:
        return None
    variance = np.var(combined)
    return max(0.0, 1.0 - np.var(residual) / variance) if variance else 0.0


def decompose(
    frame: pd.DataFrame, column: str, model_type: str = "additive", period: int | None = None
) -> Decomposition:
    """Return observed, trend, seasonal and residual series and the two component strengths."""
    observed = _valid_numeric_series(frame, column)
    if model_type not in {"additive", "multiplicative"}:
        raise ValueError("Model must be 'additive' or 'multiplicative'.")
    if period is None:
        period = _infer_period(observed.index)
    if period <= 0:
        raise ValueError("Period must be a positive number of observations.")
    if len(observed) < 2 * period:
        raise ValueError(f"Need at least {2 * period} data points for period {period}, but found {len(observed)}.")

    # Statsmodels takes one fewer than the number of points used for trend extrapolation.
    result = seasonal_decompose(observed, model=model_type, period=period, extrapolate_trend=period - 1)
    components = pd.DataFrame({
        "Observed": result.observed,
        "Trend": result.trend,
        "Seasonal": result.seasonal,
        "Residual": result.resid,
    })
    return Decomposition(
        components,
        column,
        period,
        _component_strength(result.resid, result.trend),
        _component_strength(result.resid, result.seasonal),
    )


def decomposition_figure(result: Decomposition) -> go.Figure:
    names = result.components.columns.tolist()
    figure = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=names)
    for row, name in enumerate(names, start=1):
        figure.add_trace(
            go.Scatter(
                x=result.components.index,
                y=result.components[name],
                name=name,
                mode="markers" if name == "Residual" else "lines",
            ),
            row=row,
            col=1,
        )
    figure.update_layout(
        title_text=f"Seasonal Decomposition for '{result.column}' (Period: {result.period})",
        height=800,
    )
    return figure
