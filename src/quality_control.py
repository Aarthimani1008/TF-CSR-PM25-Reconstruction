"""Basic PM2.5 input checks; no undocumented outlier removal is applied."""
import pandas as pd


def audit_panel(panel: pd.DataFrame) -> dict:
    required = {"station", "timestamp", "pm25"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Panel missing columns: {sorted(missing)}")
    values = pd.to_numeric(panel["pm25"], errors="coerce")
    return {
        "rows": int(len(panel)),
        "stations": int(panel["station"].nunique()),
        "valid_measurements": int(values.notna().sum()),
        "missing_positions": int(values.isna().sum()),
        "completeness_percent": float(values.notna().mean() * 100) if len(values) else float("nan"),
        "negative_measurements": int((values < 0).sum()),
    }
