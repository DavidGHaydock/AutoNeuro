"""Random and balanced strategies."""
import numpy as np
from .base import SearchStrategy


class RandomStrategy(SearchStrategy):
    name = "random"

    def __init__(self, seed=0):
        super().__init__(backend=None, selection_policy=None, name="random")
        self.seed = seed

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        i = rng.integers(len(task_space.points))
        acq = np.zeros(len(task_space.points)); acq[i] = 1.0
        return task_space.points[i], acq


class BalancedStrategy(SearchStrategy):
    name = "balanced"

    def __init__(self, offset=0):
        super().__init__(backend=None, selection_policy=None, name="balanced")
        self.offset = offset

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        n = len(X) if X is not None else 0
        i = (n + self.offset) % len(task_space.points)
        acq = np.zeros(len(task_space.points)); acq[i] = 1.0
        return task_space.points[i], acq
