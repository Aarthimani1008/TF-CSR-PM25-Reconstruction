"""High-level TF-CSR prediction wrapper."""
from .feature_engineering import build_candidate_features
from .tf_csr_selection import select_candidate


def reconstruct(model_pair, candidates):
    features = build_candidate_features(candidates)
    temporal_error, spatial_error = model_pair.predict_errors(features)
    return select_candidate(candidates, temporal_error, spatial_error)
