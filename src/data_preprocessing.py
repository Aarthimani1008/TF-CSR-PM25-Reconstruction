"""Canonical hourly panel construction for the April 2025 study."""
from __future__ import annotations
import pandas as pd


def build_hourly_panel(
    observations: pd.DataFrame,
    station_col: str = "station",
    timestamp_col: str = "timestamp",
    value_col: str = "pm25",
    start: str = "2025-04-01 00:00:00",
    end: str = "2025-04-30 23:00:00",
    timezone: str | None = None,
) -> pd.DataFrame:
    """Return a complete station × hourly timestamp panel.

    Input timestamps should be consistently timezone-aware or consistently naive.
    The returned table has columns station, timestamp, pm25; absent observations
    are represented as NaN. This function does not invent measurements.
    """
    required = {station_col, timestamp_col, value_col}
    missing = required.difference(observations.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    data = observations[[station_col, timestamp_col, value_col]].copy()
    data.columns = ["station", "timestamp", "pm25"]
    data["station"] = data["station"].astype(str)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data["pm25"] = pd.to_numeric(data["pm25"], errors="coerce")
    if data["timestamp"].isna().any():
        raise ValueError("Some timestamps could not be parsed.")
    if timezone:
        if data["timestamp"].dt.tz is None:
            data["timestamp"] = data["timestamp"].dt.tz_localize(timezone)
        else:
            data["timestamp"] = data["timestamp"].dt.tz_convert(timezone)
        start_ts, end_ts = pd.Timestamp(start, tz=timezone), pd.Timestamp(end, tz=timezone)
    else:
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if data.duplicated(["station", "timestamp"]).any():
        raise ValueError("Duplicate station-timestamp rows found; resolve duplicates explicitly.")
    stations = sorted(data["station"].unique())
    hours = pd.date_range(start_ts, end_ts, freq="h")
    full = pd.MultiIndex.from_product([stations, hours], names=["station", "timestamp"])
    panel = data.set_index(["station", "timestamp"]).reindex(full).reset_index()
    return panel.sort_values(["station", "timestamp"]).reset_index(drop=True)
