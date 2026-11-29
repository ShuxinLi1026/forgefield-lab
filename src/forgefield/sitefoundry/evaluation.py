from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from ..timeseries_analysis import isolation_forest
from .model import Record


def _point_counts(predicted: pd.Index, actual: pd.Index, total: int) -> dict[str, int]:
    hits = len(predicted.intersection(actual))
    return {
        "true_positives": hits,
        "false_positives": len(predicted) - hits,
        "false_negatives": len(actual) - hits,
        "true_negatives": total - len(predicted.union(actual)),
    }


def score_anomalies(root: Path, channels: list[Record], truth: list[Record]) -> Record:
    """Evaluate the production detector on labelled temperature and pressure channels."""
    by_channel = defaultdict(list)
    for event in truth:
        by_channel[event["sensor_tag"]].append(event)

    contamination = 0.05
    n_estimators = 100
    aggregate: Counter[str] = Counter()
    interval_results = []
    channel_results = []
    frames = {}
    for channel in channels:
        path = channel["telemetry_path"]
        if path not in frames:
            frames[path] = pd.read_csv(root / path, parse_dates=["timestamp"]).set_index("timestamp")
        frame = frames[path]
        sensor = channel["sensor_tag"]
        findings = isolation_forest(frame, sensor, contamination, n_estimators)
        predictions = findings.anomalies.index
        actual = pd.DatetimeIndex([])
        for event in by_channel[sensor]:
            start = pd.Timestamp(event["start_time"])
            end = pd.Timestamp(event["end_time"])
            event_index = frame.loc[start:end].index
            actual = actual.union(event_index)
            event_hits = len(predictions.intersection(event_index))
            interval_results.append({
                "event_id": event["event_id"], "detected": event_hits > 0,
                "points_detected": event_hits, "labelled_points": len(event_index),
            })
        counts = _point_counts(predictions, actual, len(findings.observed))
        aggregate.update(counts)
        channel_results.append({
            **channel, **counts, "flagged_timestamps": [timestamp.isoformat() for timestamp in predictions],
        })

    hits = aggregate["true_positives"]
    false_alarms = aggregate["false_positives"]
    misses = aggregate["false_negatives"]
    actual_negatives = false_alarms + aggregate["true_negatives"]
    interval_hits = sum(result["detected"] for result in interval_results)
    return {
        "detector": "IsolationForest",
        "parameters": {"contamination": contamination, "n_estimators": n_estimators, "random_state": 42},
        "channels_scored": len(channel_results),
        "points": {
            **aggregate,
            "precision": hits / (hits + false_alarms) if hits + false_alarms else None,
            "recall": hits / (hits + misses) if hits + misses else None,
            "false_positive_rate": false_alarms / actual_negatives if actual_negatives else None,
        },
        "intervals": {"total": len(interval_results), "hit": interval_hits, "missed": len(interval_results) - interval_hits},
        "channel_results": channel_results,
        "interval_results": interval_results,
    }
