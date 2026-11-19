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
import json
import os
import time

import numpy as np

from .core.task_space import DiscreteTaskSpace
from .search.strategies import get_strategy


class BenchmarkEngine:
    def __init__(self, task_space, surface=None, replay_values=None,
                 burn_in=5, noise_sd=0.0, strategy_names=None, seeds=(0, 1, 2),
                 record_dir=None, regret_mode="oracle", strategy_kwargs=None,
                 strategy_specs=None):
        if regret_mode not in ("oracle", "empirical"):
            raise ValueError("regret_mode must be 'oracle' (true surface) or "
                             "'empirical' (the paper's history-in-hand estimate)")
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
        self.record_dir = record_dir
        self.regret_mode = regret_mode
        self.strategy_kwargs = dict(strategy_kwargs or {})
        # strategy_specs: label -> (registry_name, kwargs) for per-label configs
        self.strategy_specs = dict(strategy_specs or {})
        self._record_counter = 0

    def _value(self, x):
        x0 = float(np.asarray(x, float).ravel()[0])
        if self.replay_values is not None:
            pts = np.asarray(self.task_space.points, float).ravel()
            i = int(np.argmin(np.abs(pts - x0)))
            return self.replay_values[i]
        return float(self.surface(x0))

    def run(self, n_blocks=30):
        records = []
        for label in self.strategy_names:
            reg_name, kwargs = self.strategy_specs.get(label, (label, self.strategy_kwargs))
            for seed in self.seeds:
                rng = np.random.default_rng(seed)
                strat = get_strategy(reg_name, **kwargs)
                name = label
                pts = np.asarray(self.task_space.points, float)
                X, y, chosen = [], [], []
                run_dir = None
                if self.record_dir is not None:
                    run_dir = os.path.join(self.record_dir, f"{name}_seed{seed}")
                    os.makedirs(run_dir, exist_ok=True)
                # experimenter-chosen burn-in: one presentation per point, cycled,
                # recorded so the dashboard shows the full session trajectory
                for i in range(min(self.burn_in, len(pts))):
                    x = pts[i % len(pts)]
                    X.append(float(x.ravel()[0]))
                    y.append(self._value(x) + rng.normal(0, self.noise_sd))
                    chosen.append(int(np.argmin(np.abs(pts - x.ravel()[0]))))
                    if run_dir is not None:
                        self._write_record(run_dir, strat, pts, float(x.ravel()[0]),
                                           None, len(y), select_ms=None, burn_in=True)
                best_true = max(self._value(p) for p in pts)
                regret = 0.0
                ranks = []
                for b in range(self.burn_in, n_blocks):
                    t0 = time.time()
                    point, acq = strat.select_next(X, y, self.task_space, rng=rng)
                    select_ms = (time.time() - t0) * 1000.0
                    x = float(np.asarray(point).ravel()[0])
                    val = self._value(x) + rng.normal(0, self.noise_sd)
                    if self.regret_mode == "oracle":
                        regret += best_true - val
                    else:
                        running = np.array([np.mean(np.asarray(y)[np.array(chosen) == i])
                                            if i in chosen else -np.inf for i in range(len(pts))])
                        regret += max(running) - val
                    # mean rank: rank of the chosen condition among the current
                    # running per-task means (1 = best), the paper's rank metric
                    if b > self.burn_in and len(chosen) > 1:
                        running2 = {i: np.mean(np.asarray(y)[np.array(chosen) == i])
                                    for i in set(chosen)}
                        ch = chosen[-1]
                        ranks.append(1 + sum(1 for v in running2.values() if v > running2[ch]))
                    X.append(x)
                    y.append(val)
                    chosen.append(int(np.argmin(np.abs(pts - x))))
                    if run_dir is not None:
                        self._write_record(run_dir, strat, pts, x, acq, len(y),
                                           select_ms=select_ms)
                best_idx = int(np.argmax([self._value(p) for p in pts]))
                on_best = np.mean([c == best_idx for c in chosen[self.burn_in:]]) \
                    if n_blocks > self.burn_in else float("nan")
                records.append({
                    "strategy": name, "seed": seed,
                    "mean_rank": float(np.mean(ranks)) if ranks else None,
                    "record_dir": run_dir,
                    "final_cumulative_regret": float(regret),
                    "on_best_fraction": float(on_best),
                    "mean_y": float(np.mean(y)),
                    "trajectory": chosen,
                })
        return records

    def _write_record(self, run_dir, strat, pts, x, acq, n_obs, select_ms=None,
                      burn_in=False):
        """Dashboard-readable decision record (the search module's schema)."""
        backend = getattr(strat, "backend", None)
        post = None
        if backend is not None:
            try:
                post = backend.posterior(np.asarray(pts, float))
            except Exception:
                post = None
        pts_flat = np.asarray(pts, float).ravel()
        idx = int(np.argmin(np.abs(pts_flat - x)))
        task_id = self.task_space.task_ids[idx] if getattr(self.task_space, "task_ids", None) else None
        record = {
            "chosen_point": [float(x)],
            "chosen_task_id": task_id,
            "candidate_coords": np.asarray(pts, float).ravel().tolist(),
            "selection_values": (np.asarray(acq, float).tolist() if acq is not None else None),
            "posterior_mean": np.asarray(post.mean, float).tolist() if post is not None else None,
            "posterior_variance": np.asarray(post.variance, float).tolist() if post is not None else None,
            "selection_policy": ("burn_in" if burn_in else
                                 getattr(strat, "selection_policy_name",
                                         getattr(strat, "name", None))),
            "n_observations": int(n_obs),
            "selection_ms": float(select_ms) if select_ms is not None else None,
            "wall_clock": time.time(),
        }
        self._record_counter += 1
        path = os.path.join(run_dir, f"agent_decision_block{self._record_counter:04d}.json")
        with open(path, "w") as f:
            json.dump(record, f)
