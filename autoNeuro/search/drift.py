# truth abuv owt
"""Stream-level drift / regime-change monitor (roadmap B4).

Page-Hinkley change detection on the per-block metric stream: the cumulative sum
of deviations from the running mean is tracked against its running minimum, and a
regime change is flagged when the gap exceeds the threshold. Dependency-free,
online, and interpretable (the direction of the flagged deviation says whether
the metric rose or fell, e.g. fatigue onset versus learning).

The monitor returns verdicts the search module can act on (schedule change or
stop), and records each flagged regime with the block index, the mean before the
change and the accumulated deviation, for the session audit (B5).
"""
import numpy as np


class PageHinkley:
    """Page-Hinkley cumulative-sum change detector (Page 1954), both polarities."""

    def __init__(self, delta=0.005, lam=50.0, min_obs=10):
        if delta <= 0:
            raise ValueError("delta must be positive")
        if lam <= 0:
            raise ValueError("lam must be positive")
        self.delta = delta
        self.lam = lam
        self.min_obs = int(min_obs)
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = 0.0
        self.cusum = 0.0
        self.cusum_min = 0.0
        self.cusum_max = 0.0
        return self

    def update(self, x):
        """Add one observation; returns True when a regime change is flagged
        (both polarities: upward and downward mean shifts)."""
        x = float(x)
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.cusum += x - self.mean - self.delta
        self.cusum_min = min(self.cusum_min, self.cusum)
        self.cusum_max = max(self.cusum_max, self.cusum)
        up = self.cusum - self.cusum_min
        down = self.cusum_max - self.cusum
        if self.n > self.min_obs and max(up, down) > self.lam:
            self.reset()
            return True
        return False


class DriftMonitor:
    """B4 stream-level monitor: one Page-Hinkley detector on the metric stream,
    with a regimes record for the session audit."""

    def __init__(self, delta=0.005, lam=50.0, min_obs=10):
        self.detector = PageHinkley(delta=delta, lam=lam, min_obs=min_obs)
        self.regimes = []  # one dict per flagged change
        self.block_index = 0

    def update(self, metric_value):
        """Add the current block's metric value; returns a verdict dict.

        verdict = {"changed": bool, "block": int, "mean_before": float,
                   "direction": +1/-1/0} — direction is the sign of the mean
        shift that triggered the flag (rose / fell)."""
        self.block_index += 1
        mean_before = self.detector.mean
        changed = self.detector.update(metric_value)
        if not changed:
            return {"changed": False, "block": self.block_index,
                    "mean_before": float(mean_before), "direction": 0}
        direction = 1 if float(metric_value) >= mean_before else -1
        record = {"changed": True, "block": self.block_index,
                  "mean_before": float(mean_before),
                  "value_at_flag": float(metric_value),
                  "direction": direction}
        self.regimes.append(record)
        return dict(record)
