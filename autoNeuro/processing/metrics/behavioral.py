"""BehavioralAccuracy - button-press objective (interface; needs meta['correct'])."""
import numpy as np


class BehavioralAccuracy:
    name = "behavioral_accuracy"

    def compute(self, data, design_matrix, meta=None):
        if meta is None or "correct" not in meta:
            raise ValueError("requires meta['correct'] per block")
        return float(np.mean(np.asarray(meta["correct"], float))), None, {}

class BehavioralDPrime:
    """d-prime from per-block hit and false-alarm rates (meta['hits'],
    meta['false_alarms']); rates are clipped away from 0/1 (Macmillan & Kaplan)."""

    name = "behavioral_d_prime"

    def compute(self, data, design_matrix, meta=None):
        from scipy.stats import norm
        if meta is None or "hits" not in meta or "false_alarms" not in meta:
            raise ValueError("requires meta['hits'] and meta['false_alarms']")
        hits = np.clip(np.asarray(meta["hits"], float), 1e-3, 1 - 1e-3)
        fas = np.clip(np.asarray(meta["false_alarms"], float), 1e-3, 1 - 1e-3)
        dp = norm.ppf(hits) - norm.ppf(fas)
        return float(np.mean(dp)), None, {"d_prime_per_block": dp.tolist()}


class BehavioralTapRate:
    """Tap rate: taps per second from meta['taps'] and meta['block_duration']."""

    name = "behavioral_tap_rate"

    def compute(self, data, design_matrix, meta=None):
        if meta is None or "taps" not in meta or "block_duration" not in meta:
            raise ValueError("requires meta['taps'] and meta['block_duration']")
        taps = np.asarray(meta["taps"], float)
        dur = np.asarray(meta["block_duration"], float)
        rates = taps / np.maximum(dur, 1e-6)
        return float(np.mean(rates)), None, {"tap_rate_per_block": rates.tolist()}

