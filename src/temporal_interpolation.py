"""Same-station linear interpolation candidate generation."""
import numpy as np
import pandas as pd


def temporal_candidate(series: pd.Series) -> pd.Series:
    """Interpolate only internal gaps; leading/trailing gaps remain unsupported."""
    values = pd.to_numeric(series, errors="coerce")
    return values.interpolate(method="linear", limit_area="inside")
