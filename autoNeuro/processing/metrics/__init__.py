"""Metric registry (P0)."""
from .glm_diff import TwoRegionsGLMDiff
from .kalman_diff import TwoRegionsGLMKalman
from .prewhitened_diff import TwoRegionsGLMPrewhitened
from .extra_metrics import PercentSignalChange, PairCorrelation, DyscoEntropy, WeightedSum
from .glm_contrast import GLMContrast
from .decoding import DecodingAccuracy
from .rsa import RSADissimilarity
from .behavioral import BehavioralAccuracy, BehavioralDPrime, BehavioralTapRate

METRIC_REGISTRY = {
    "two_regions_glm_diff": TwoRegionsGLMDiff,
    "two_regions_glm_kalman": TwoRegionsGLMKalman,
    "two_regions_glm_prewhitened": TwoRegionsGLMPrewhitened,
    "glm_contrast": GLMContrast,
    "decoding_accuracy": DecodingAccuracy,
    "rsa_dissimilarity": RSADissimilarity,
    "behavioral_accuracy": BehavioralAccuracy,
    "behavioral_d_prime": BehavioralDPrime,
    "behavioral_tap_rate": BehavioralTapRate,
    "percent_signal_change": PercentSignalChange,
    "pair_correlation": PairCorrelation,
    "dysco_entropy": DyscoEntropy,
    "weighted_sum": WeightedSum,
}


def get_metric(name, **kwargs):
    if name not in METRIC_REGISTRY:
        raise ValueError(f"Unknown metric: {name}. Available: {list(METRIC_REGISTRY)}")
    return METRIC_REGISTRY[name](**kwargs)
