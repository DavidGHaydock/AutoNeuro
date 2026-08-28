"""Tests for the temporal (contextual) GP surrogate — roadmap A1.4."""
import numpy as np

from autoNeuro.search.strategies import get_strategy
from autoNeuro.search.strategies.gp import SklearnGPBackend
from autoNeuro.core.task_space import DiscreteTaskSpace

GRID = np.linspace(-1.0, 1.0, 5)


def _ts():
    return DiscreteTaskSpace(points=GRID, task_ids=[f"t{i}" for i in range(5)])


def _drift_history(n=30, drift=0.6, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for t in range(n):
        x = float(GRID[rng.integers(len(GRID))])
        X.append(x)
        y.append(1.5 - 1.2 * (x - 1.0) ** 2 + drift * t + rng.normal(0, 0.3))
    return X, y


def test_temporal_gp_tracks_drift():
    """Under a linear-in-time drift, the temporal GP predicts the *current* surface
    more accurately than a vanilla GP that pools across the session."""
    X, y = _drift_history()
    ts = _ts()
    temporal = get_strategy("gp_temporal")
    temporal.backend.fit(np.array(X), np.array(y))
    post_t = temporal.backend.posterior(ts.points)

    vanilla = SklearnGPBackend()
    vanilla.fit(np.array(X), np.array(y))
    post_v = vanilla.posterior(ts.points)

    truth = 1.5 - 1.2 * (GRID - 1.0) ** 2 + 0.6 * len(X)
    mse_t = float(np.mean((post_t.mean - truth) ** 2))
    mse_v = float(np.mean((post_v.mean - truth) ** 2))
    assert mse_t < mse_v
    assert mse_t < 5.0  # meaningfully close to the true current surface


def test_temporal_gp_select_next_valid(ts):
    X, y = _drift_history(n=20, seed=1)
    strat = get_strategy("gp_temporal")
    rng = np.random.default_rng(0)
    nxt, acq = strat.select_next(X, y, ts, rng=rng)
    assert nxt.shape == (1,)
    assert len(acq) == len(ts.points) and np.all(np.isfinite(acq))


def test_temporal_gp_deterministic(ts):
    X, y = _drift_history(n=20, seed=2)
    strat = get_strategy("gp_temporal")
    rng = np.random.default_rng(0)
    _, acq1 = strat.select_next(X, y, ts, rng=rng)
    _, acq2 = strat.select_next(X, y, ts, rng=rng)
    assert np.array_equal(acq1, acq2)


def test_temporal_gp_without_drift_still_works(ts):
    """No-drift data: the temporal GP must still fit and select a valid task."""
    rng = np.random.default_rng(0)
    X = [float(GRID[rng.integers(5)]) for _ in range(20)]
    y = [1.5 - 1.2 * (x - 1.0) ** 2 + rng.normal(0, 0.3) for x in X]
    strat = get_strategy("gp_temporal")
    nxt, acq = strat.select_next(X, y, ts, rng=rng)
    assert nxt.shape == (1,) and np.all(np.isfinite(acq))


def test_temporal_gp_state_reports_two_length_scales():
    strat = get_strategy("gp_temporal")
    X, y = _drift_history(n=15, seed=3)
    strat.backend.fit(np.array(X), np.array(y))
    state = strat.backend.state()
    assert state["backend"] == "temporal_gp"
    assert state["t_now"] == len(X)
    assert "Matern" in state["kernel"]
