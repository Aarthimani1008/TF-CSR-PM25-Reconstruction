"""Point-estimate metrics for paired reference and prediction arrays."""
import numpy as np


def regression_metrics(actual, predicted):
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    if len(y) == 0:
        return {"n": 0, "MAE": float("nan"), "RMSE": float("nan")}
    e = p - y
    return {"n": int(len(y)), "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2)))}
