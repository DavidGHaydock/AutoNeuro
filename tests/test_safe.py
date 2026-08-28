"""Tests for the safe-search wrapper — roadmap A1.5."""
import numpy as np

from autoNeuro.search.strategies import get_strategy
from autoNeuro.core.task_space import DiscreteTaskSpace

GRID = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


def _ts():
    return DiscreteTaskSpace(points=GRID, task_ids=["fast_tap", "slow_tap", "rest",
                                                    "low_opac_checker", "high_opac_checker"])


def _nonnegative_safety(posterior, task_space):
    return (task_space.points[:, 0] >= 0.0).astype(float)


def test_safe_never_selects_unsafe_tasks():
    ts = _ts()
    strat = get_strategy("safe", base_name="gp_ucb", safety_fn=_nonnegative_safety, threshold=0.5)
    rng = np.random.default_rng(0)
    X = [float(p[0]) for p in ts.points[rng.choice(len(ts.points), size=5, replace=False)]]
    y = [1.5 - 1.2 * (x - 1.0) ** 2 + rng.normal(0, 0.5) for x in X]
    for _ in range(10):
        nxt, acq = strat.select_next(X, y, ts, rng=rng)
        assert float(nxt[0]) >= 0.0  # never an unsafe task
        assert np.isfinite(acq).any()
        X.append(float(nxt[0]))
        y.append(1.5 - 1.2 * (float(nxt[0]) - 1.0) ** 2 + rng.normal(0, 0.5))


def test_safe_fallback_when_nothing_is_safe():
    ts = _ts()
    strat = get_strategy("safe", base_name="gp_ucb",
                         safety_fn=lambda post, ts: np.zeros(len(ts.points)),
                         threshold=0.5)
    rng = np.random.default_rng(1)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [float(i) for i in range(5)]
    nxt, acq = strat.select_next(X, y, ts, rng=rng)
    assert nxt.shape == (1,)
    assert np.isfinite(acq).any()  # falls back to max-safety tasks, loop does not stall


def test_safe_without_safety_fn_equals_base_eligibility():
    ts = _ts()
    strat = get_strategy("safe", base_name="gp_ucb")  # no constraint: everything safe
    rng = np.random.default_rng(2)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [1.5 - 1.2 * (x[0] - 1.0) ** 2 + rng.normal(0, 0.5) for x in X]
    nxt, acq = strat.select_next(X, y, ts, rng=rng)
    assert nxt.shape == (1,) and np.all(np.isfinite(acq))


def test_safe_requires_surrogate_base():
    import pytest
    with pytest.raises(ValueError):
        get_strategy("safe", base_name="lucb")


def test_safe_forwards_y_var():
    ts = _ts()
    strat = get_strategy("safe", base_name="gp_fixednoise", safety_fn=_nonnegative_safety, threshold=0.5)
    rng = np.random.default_rng(3)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [float(i) for i in range(5)]
    nxt, _ = strat.select_next(X, y, ts, rng=rng, y_var=np.linspace(0.1, 0.5, 5))
    assert nxt.shape == (1,)
