# truth abuv owt
"""Offline benchmarking engine (the paper's simulated-demonstration machinery).

Runs every registered search strategy on a task space against a synthetic
response surface (or a recorded replay environment) over a fixed block
budget, with an experimenter-chosen burn-in, and reports per-strategy, per-
seed records: final cumulative regret against the true surface, the fraction
of post-burn-in blocks spent on the true-best condition, and the trajectory.
This is the toolbox-side counterpart of the figure-generation benchmarks
behind the paper's simulated demonstration.
"""
import numpy as np

from .core.task_space import DiscreteTaskSpace
from .search.strategies import get_strategy


class BenchmarkEngine:
    def __init__(self, task_space, surface=None, replay_values=None,
                 burn_in=5, noise_sd=0.0, strategy_names=None, seeds=(0, 1, 2)):
        self.task_space = task_space
        if surface is None and replay_values is None:
            raise ValueError("provide a surface or replay_values")
        self.surface = surface
        self.replay_values = np.asarray(replay_values, float) if replay_values is not None else None
        if self.replay_values is not None:
            pts = np.asarray(task_space.points, float).ravel()
            if len(self.replay_values) != len(pts):
                raise ValueError("replay_values must be one value per task-space point")
        self.burn_in = int(burn_in)
        self.noise_sd = float(noise_sd)
        self.strategy_names = list(strategy_names or ["gp_ucb", "random", "balanced"])
        self.seeds = tuple(seeds)

    def _value(self, x):
        x0 = float(np.asarray(x, float).ravel()[0])
        if self.replay_values is not None:
            pts = np.asarray(self.task_space.points, float).ravel()
            i = int(np.argmin(np.abs(pts - x0)))
            return self.replay_values[i]
        return float(self.surface(x0))

    def run(self, n_blocks=30):
        records = []
        for name in self.strategy_names:
            for seed in self.seeds:
                rng = np.random.default_rng(seed)
                strat = get_strategy(name)
                pts = np.asarray(self.task_space.points, float)
                X, y, chosen = [], [], []
                # experimenter-chosen burn-in: one presentation per point, cycled
                for i in range(min(self.burn_in, len(pts))):
                    x = pts[i % len(pts)]
                    X.append(float(x.ravel()[0]))
                    y.append(self._value(x) + rng.normal(0, self.noise_sd))
                    chosen.append(int(np.argmin(np.abs(pts - x.ravel()[0]))))
                best_true = max(self._value(p) for p in pts)
                regret = 0.0
                for b in range(self.burn_in, n_blocks):
                    point, acq = strat.select_next(X, y, self.task_space, rng=rng)
                    x = float(np.asarray(point).ravel()[0])
                    val = self._value(x) + rng.normal(0, self.noise_sd)
                    regret += best_true - val
                    X.append(x)
                    y.append(val)
                    chosen.append(int(np.argmin(np.abs(pts - x))))
                best_idx = int(np.argmax([self._value(p) for p in pts]))
                on_best = np.mean([c == best_idx for c in chosen[self.burn_in:]]) \
                    if n_blocks > self.burn_in else float("nan")
                records.append({
                    "strategy": name, "seed": seed,
                    "final_cumulative_regret": float(regret),
                    "on_best_fraction": float(on_best),
                    "mean_y": float(np.mean(y)),
                    "trajectory": chosen,
                })
        return records
