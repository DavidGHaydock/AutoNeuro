"""Tests for the empirical bandit strategies (fixed-budget best-task identification)."""
import numpy as np

from autoNeuro.search.strategies import get_strategy
from autoNeuro.core.task_space import DiscreteTaskSpace

GRID = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
ARM_MEANS = np.array([-2.0, -1.0, 0.0, 1.0, 3.0])  # best task at +1.0 (index 4)


def _ts():
    return DiscreteTaskSpace(points=GRID, task_ids=[f"t{i}" for i in range(5)])


def _run_bandit(strategy, n_rounds=150, seed=0):
    rng = np.random.default_rng(seed)
    ts = _ts()
    X, y = [], []
    for _ in range(n_rounds):
        nxt, acq = strategy.select_next(X, y, ts, rng=rng)
        i = int(np.argmin(np.abs(GRID - float(nxt[0]))))
        X.append(float(nxt[0]))
        y.append(ARM_MEANS[i] + rng.normal(0, 1.0))
    return X, y


def _empirical_argmax(X, y):
    means = {float(g): np.mean([yy for xx, yy in zip(X, y) if float(xx) == float(g)]) for g in GRID}
    return max(means, key=means.get)


def test_lucb_identifies_best_task():
    strat = get_strategy("lucb", beta=2.0, seed=0)
    X, y = _run_bandit(strat)
    assert _empirical_argmax(X, y) == 1.0


def test_successive_elimination_identifies_best_task():
    strat = get_strategy("successive_elimination", beta=2.0, seed=1)
    X, y = _run_bandit(strat)
    assert _empirical_argmax(X, y) == 1.0


def test_lucb_visits_every_task_first():
    strat = get_strategy("lucb", seed=0)
    rng = np.random.default_rng(0)
    ts = _ts()
    X, y = [], []
    visited = set()
    for _ in range(5):
        nxt, _ = strat.select_next(X, y, ts, rng=rng)
        visited.add(float(nxt[0]))
        X.append(float(nxt[0]))
        y.append(0.0)
    assert visited == {float(g) for g in GRID}


def test_bandit_empty_history_returns_valid_point():
    strat = get_strategy("lucb", seed=0)
    nxt, acq = strat.select_next([], [], _ts(), rng=np.random.default_rng(0))
    assert nxt.shape == (1,) and len(acq) == 5 and np.isfinite(acq).all()


def test_bandit_accepts_y_var_kwarg():
    strat = get_strategy("successive_elimination", seed=0)
    rng = np.random.default_rng(0)
    ts = _ts()
    X = list(GRID[rng.choice(5, size=5, replace=False)])
    y = list(ARM_MEANS[rng.choice(5, size=5, replace=False)] + rng.normal(0, 1, 5))
    nxt, _ = strat.select_next(X, y, ts, rng=rng, y_var=np.ones(len(y)))
    assert nxt.shape == (1,)
