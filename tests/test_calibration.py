"""Tests for the surrogate calibration review — roadmap B3."""
import json
import os

import numpy as np

from autoNeuro.search.calibration import calibration_summary
from autoNeuro.search.strategies import get_strategy
from autoNeuro.core.config import Config
from autoNeuro.search import SearchModule

GRID = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


def _history(n=30, drift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X = [float(GRID[rng.integers(len(GRID))]) for _ in range(n)]
    y = [1.5 - 1.2 * (x - 1.0) ** 2 + rng.normal(0, 0.8) for x in X]
    if drift:
        y = [v + drift * (1 if i >= n - 8 else 0) for i, v in enumerate(y)]
    return X, y


def test_calibration_well_specified():
    X, y = _history(seed=0)
    strat = get_strategy("gp_ucb")
    cal = calibration_summary(X, y, strat)
    assert cal is not None
    assert cal["holdout"] is True
    assert cal["degeneracy_flag"] is False
    assert cal["miscalibration_flag"] is False
    assert cal["coverage_95"] > 0.7
    assert cal["n_train"] + cal["n_holdout"] == len(y)


def test_calibration_flags_drift():
    X, y = _history(drift=8.0, seed=1)
    strat = get_strategy("gp_ucb")
    cal = calibration_summary(X, y, strat)
    assert cal is not None
    assert cal["miscalibration_flag"] is True
    assert cal["coverage_95"] < 0.5


def test_calibration_too_small_returns_none():
    X, y = _history(n=6, seed=2)
    strat = get_strategy("gp_ucb")
    assert calibration_summary(X, y, strat) is None


def test_calibration_without_surrogate_returns_none():
    X, y = _history(seed=3)
    strat = get_strategy("lucb")
    assert calibration_summary(X, y, strat) is None


def test_decision_record_contains_calibration(tmp_path):
    from autoNeuro.core.task_space import DiscreteTaskSpace
    ts = DiscreteTaskSpace(points=GRID, task_ids=[f"t{i}" for i in range(5)])
    rng = np.random.default_rng(4)
    X = [float(GRID[rng.integers(5)]) for _ in range(20)]
    y = [1.5 - 1.2 * (x - 1.0) ** 2 + rng.normal(0, 0.8) for x in X]
    sm = SearchModule(Config(search_strategy="gp_ucb"))
    sm.select_next_task(X, y, ts, save_path=str(tmp_path), rng=rng)
    records = [f for f in os.listdir(tmp_path) if f.startswith("decision_block")]
    assert records
    with open(os.path.join(tmp_path, sorted(records)[-1])) as f:
        rec = json.load(f)
    assert "calibration" in rec
    assert rec["calibration"] is None or rec["calibration"]["holdout"] is True
