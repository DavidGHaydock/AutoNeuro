"""BehavioralAccuracy - button-press objective (interface; needs meta['correct'])."""
import numpy as np


class BehavioralAccuracy:
    name = "behavioral_accuracy"

    def compute(self, data, design_matrix, meta=None):
        if meta is None or "correct" not in meta:
            raise ValueError("requires meta['correct'] per block")
        return float(np.mean(np.asarray(meta["correct"], float))), None, {}
