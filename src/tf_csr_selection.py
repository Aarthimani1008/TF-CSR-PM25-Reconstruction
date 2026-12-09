"""TF-CSR predicted-error candidate selection with single-candidate fallback."""
import numpy as np
import pandas as pd


def select_candidate(frame: pd.DataFrame, predicted_temporal_error, predicted_spatial_error) -> pd.DataFrame:
    required = {"temporal_prediction", "spatial_prediction"}
    if required.difference(frame.columns):
        raise ValueError("Input must contain temporal_prediction and spatial_prediction")
    out = frame.copy()
    te = np.asarray(predicted_temporal_error, dtype=float)
    se = np.asarray(predicted_spatial_error, dtype=float)
    if len(te) != len(out) or len(se) != len(out):
        raise ValueError("Predicted-error arrays must match input row count")
    t_ok = pd.to_numeric(out["temporal_prediction"], errors="coerce").notna().to_numpy()
    s_ok = pd.to_numeric(out["spatial_prediction"], errors="coerce").notna().to_numpy()
    both = t_ok & s_ok & np.isfinite(te) & np.isfinite(se)
    choose_t = both & (te <= se)
    choose_s = both & (se < te)
    only_t = t_ok & ~s_ok
    only_s = s_ok & ~t_ok
    out["predicted_temporal_error"] = te
    out["predicted_spatial_error"] = se
    out["selected_prediction"] = np.nan
    out["selected_method"] = "UNSUPPORTED"
    out.loc[choose_t | only_t, "selected_prediction"] = pd.to_numeric(out.loc[choose_t | only_t, "temporal_prediction"])
    out.loc[choose_s | only_s, "selected_prediction"] = pd.to_numeric(out.loc[choose_s | only_s, "spatial_prediction"])
    out.loc[choose_t | only_t, "selected_method"] = "TEMPORAL"
    out.loc[choose_s | only_s, "selected_method"] = "SPATIAL_IDW"
    return out
