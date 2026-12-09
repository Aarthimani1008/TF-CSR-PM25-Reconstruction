"""Independent candidate-specific absolute-error prediction models."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from .feature_engineering import FEATURE_COLUMNS, build_candidate_features

MODEL_PARAMS = dict(
    loss="squared_error", learning_rate=0.03, max_iter=150,
    max_leaf_nodes=7, min_samples_leaf=20,
    l2_regularization=5.0, random_state=20261111,
)


class CandidateErrorModels:
    """Fit separate temporal and spatial models to log1p absolute error.

    Training table must include FEATURE_COLUMNS plus actual, temporal_prediction
    and spatial_prediction. Fit this object only on the paper's model-fitting
    partition; do not include calibration or held-out test targets.
    """
    def __init__(self):
        self.temporal_model = HistGradientBoostingRegressor(**MODEL_PARAMS)
        self.spatial_model = HistGradientBoostingRegressor(**MODEL_PARAMS)
        self.is_fitted = False

    def fit(self, train: pd.DataFrame):
        required = {"timestamp", "gap_duration", "gap_position", "relative_gap_position",
                    "temporal_prediction", "spatial_prediction", "available_neighbour_count",
                    "neighbour_mean", "neighbour_std", "actual"}
        missing = required.difference(train.columns)
        if missing:
            raise ValueError(f"Training data missing columns: {sorted(missing)}")
        X = build_candidate_features(train)
        y_t = np.log1p(np.abs(pd.to_numeric(train["actual"], errors="coerce") - pd.to_numeric(train["temporal_prediction"], errors="coerce")))
        y_s = np.log1p(np.abs(pd.to_numeric(train["actual"], errors="coerce") - pd.to_numeric(train["spatial_prediction"], errors="coerce")))
        valid_t = np.isfinite(y_t.to_numpy())
        valid_s = np.isfinite(y_s.to_numpy())
        if valid_t.sum() < 2 or valid_s.sum() < 2:
            raise ValueError("Insufficient valid labelled rows to fit both candidate-error models.")
        self.temporal_model.fit(X.loc[valid_t], y_t.loc[valid_t])
        self.spatial_model.fit(X.loc[valid_s], y_s.loc[valid_s])
        self.is_fitted = True
        return self

    def predict_errors(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before predict_errors().")
        X = features[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
        pred_t = np.expm1(self.temporal_model.predict(X))
        pred_s = np.expm1(self.spatial_model.predict(X))
        return np.maximum(pred_t, 0), np.maximum(pred_s, 0)
