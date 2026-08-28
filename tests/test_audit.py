"""Tests for the session-end audit report — roadmap B5."""
import json
import os

import numpy as np

from autoNeuro.search.audit import audit_session, write_audit_report
from autoNeuro.search.strategies import get_strategy
from autoNeuro.core.task_space import DiscreteTaskSpace

GRID = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


def _ts():
    return DiscreteTaskSpace(points=GRID, task_ids=["fast_tap", "slow_tap", "rest",
                                                    "low_opac_checker", "high_opac_checker"])


def _history(n=30, seed=0):
    rng = np.random.default_rng(seed)
    X = [float(GRID[rng.integers(len(GRID))]) for _ in range(n)]
    y = [1.5 - 1.2 * (x - 1.0) ** 2 + rng.normal(0, 0.8) for x in X]
    return X, y


def test_audit_structure_with_gp(ts):
    X, y = _history()
    strat = get_strategy("gp_ucb")
    rep = audit_session(X, y, ts, strat)
    assert rep["n_observations"] == len(y)
    assert len(rep["per_task"]) == len(ts.points)
    assert sum(t["n_visits"] for t in rep["per_task"]) == len(y)
    assert rep["top_task"] in ts.task_ids
    assert 0.0 <= rep["identification_confidence"] <= 1.0
    assert abs(sum(rep["argmax_probabilities"].values()) - 1.0) < 1e-6
    assert rep["top_task"] == max(rep["posterior_mean"], key=rep["posterior_mean"].get)
    assert "calibration" in rep


def test_audit_without_surrogate_omits_posterior(ts):
    X, y = _history(seed=1)
    strat = get_strategy("lucb")
    rep = audit_session(X, y, ts, strat)
    assert rep["n_observations"] == len(y)
    assert "argmax_probabilities" not in rep
    assert "calibration" in rep and rep["calibration"] is None


def test_audit_write_round_trip(tmp_path, ts):
    X, y = _history(seed=2)
    strat = get_strategy("gp_ucb")
    rep = audit_session(X, y, ts, strat)
    path = write_audit_report(rep, str(tmp_path))
    assert os.path.exists(path)
    with open(path) as f:
        loaded = json.load(f)
    assert loaded["top_task"] == rep["top_task"]
    assert loaded["n_observations"] == len(y)


def test_audit_identifies_clear_winner(ts):
    """With a strong, visited contrast the identification confidence must be high."""
    rng = np.random.default_rng(3)
    X, y = [], []
    for x in GRID:
        for _ in range(4):  # every task visited several times
            X.append(float(x))
            y.append(5.0 if float(x) == 1.0 else -3.0 + rng.normal(0, 0.3))
    strat = get_strategy("gp_ucb")
    rep = audit_session(X, y, ts, strat)
    assert rep["identification_confidence"] > 0.9
    assert rep["top_task"] == "high_opac_checker"  # surface optimum at x = +1.0
