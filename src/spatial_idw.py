"""Spatial inverse-distance-weighting candidate generation."""
import numpy as np


def idw_estimate(values, distances, power: float = 2.0, min_neighbours: int = 1):
    """Estimate a target from simultaneous neighbour values and distances.

    Distances must be positive and expressed in one consistent unit. Missing or
    non-finite pairs are ignored. A station at zero distance is rejected because
    it indicates a target/neighbor identity or coordinate problem.
    """
    v = np.asarray(values, dtype=float)
    d = np.asarray(distances, dtype=float)
    if v.shape != d.shape:
        raise ValueError("values and distances must have the same shape")
    if power <= 0:
        raise ValueError("power must be positive")
    valid = np.isfinite(v) & np.isfinite(d)
    if np.any(d[valid] <= 0):
        raise ValueError("All valid neighbour distances must be > 0")
    v, d = v[valid], d[valid]
    if len(v) < min_neighbours:
        return np.nan
    weights = 1.0 / np.power(d, power)
    return float(np.sum(weights * v) / np.sum(weights))
