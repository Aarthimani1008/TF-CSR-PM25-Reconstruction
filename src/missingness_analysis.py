"""Station-level and temporal missingness summaries."""
import pandas as pd


def station_missingness(panel: pd.DataFrame) -> pd.DataFrame:
    required = {"station", "timestamp", "pm25"}
    if required.difference(panel.columns):
        raise ValueError("Expected station, timestamp and pm25 columns.")
    out = panel.groupby("station", dropna=False).agg(
        expected_hours=("timestamp", "size"),
        valid_hours=("pm25", "count"),
    ).reset_index()
    out["missing_hours"] = out["expected_hours"] - out["valid_hours"]
    out["missing_percent"] = 100 * out["missing_hours"] / out["expected_hours"].replace(0, pd.NA)
    return out


def missing_blocks(panel: pd.DataFrame) -> pd.DataFrame:
    """Identify contiguous missing hourly runs separately for each station."""
    rows = []
    for station, group in panel.sort_values("timestamp").groupby("station"):
        g = group.reset_index(drop=True)
        missing = g["pm25"].isna()
        run_id = missing.ne(missing.shift(fill_value=False)).cumsum()
        for _, block in g[missing].groupby(run_id[missing]):
            rows.append({"station": station, "start": block["timestamp"].iloc[0],
                         "end": block["timestamp"].iloc[-1], "duration_hours": len(block)})
    return pd.DataFrame(rows, columns=["station", "start", "end", "duration_hours"])
