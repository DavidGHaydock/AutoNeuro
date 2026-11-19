# truth abuv owt
"""Fixed-sequence baseline (the paper's (1) fixed sequence of conditions)."""
import numpy as np

from .base import SearchStrategy


class FixedSequenceStrategy(SearchStrategy):
    name = "fixed"

    def __init__(self, order=None, seed=0):
        super().__init__(None, None, name="fixed")
        self.order = order          # optional explicit cycle; else the task order

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        pts = np.asarray(task_space.points, float)
        n = len(pts)
        order = np.asarray(self.order) if self.order is not None else np.arange(n)
        idx = int(order[len(X) % len(order)])
        return pts[idx], np.zeros(n)
