"""Feature construction matching the feature groups stated in the paper."""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "hour_of_day", "day_of_month", "gap_duration", "gap_position",
    "relative_gap_position", "temporal_prediction", "spatial_prediction",
    "temporal_spatial_disagreement", "available_neighbour_count",
    "neighbour_mean", "neighbour_std",
]


def build_candidate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the common candidate feature matrix from canonical input columns.

    Required columns: timestamp, gap_duration, gap_position,
    relative_gap_position, temporal_prediction, spatial_prediction,
    available_neighbour_count, neighbour_mean, neighbour_std.
    """
    required = set(FEATURE_COLUMNS) - {"hour_of_day", "day_of_month", "temporal_spatial_disagreement"}
    missing = required.difference(frame.columns)
    if missing or "timestamp" not in frame.columns:
        raise ValueError(f"Missing feature inputs: {sorted(missing | ({'timestamp'} if 'timestamp' not in frame else set()))}")
    out = pd.DataFrame(index=frame.index)
    ts = pd.to_datetime(frame["timestamp"], errors="coerce")
    if ts.isna().any():
        raise ValueError("Invalid timestamps in feature input.")
    out["hour_of_day"] = ts.dt.hour
    out["day_of_month"] = ts.dt.day
    for col in required:
        out[col] = pd.to_numeric(frame[col], errors="coerce")
    out["temporal_spatial_disagreement"] = (
        out["temporal_prediction"] - out["spatial_prediction"]
    ).abs()
    return out[FEATURE_COLUMNS]
