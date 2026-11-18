"""Metric registry (P0)."""
from .glm_diff import TwoRegionsGLMDiff
from .kalman_diff import TwoRegionsGLMKalman
from .glm_contrast import GLMContrast
from .decoding import DecodingAccuracy
from .rsa import RSADissimilarity
from .behavioral import BehavioralAccuracy

METRIC_REGISTRY = {
    "two_regions_glm_diff": TwoRegionsGLMDiff,
    "two_regions_glm_kalman": TwoRegionsGLMKalman,
    "glm_contrast": GLMContrast,
    "decoding_accuracy": DecodingAccuracy,
    "rsa_dissimilarity": RSADissimilarity,
    "behavioral_accuracy": BehavioralAccuracy,
}


def get_metric(name, **kwargs):
    if name not in METRIC_REGISTRY:
        raise ValueError(f"Unknown metric: {name}. Available: {list(METRIC_REGISTRY)}")
    return METRIC_REGISTRY[name](**kwargs)
