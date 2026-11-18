# truth abuv owt
"""Tests for the GP-Hedge portfolio strategy — roadmap A3.3."""
import numpy as np
import pytest

from autoNeuro.search.strategies import get_strategy
from autoNeuro.search.strategies.portfolio import PortfolioStrategy, DEFAULT_POLICIES


def _surface(x):
    return 1.5 - 1.2 * (x - 1.0) ** 2


def _run(ts, strategy, n_blocks=40, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for x in [-1.0, 1.0]:                     # loop-style burn-in before the strategy runs
        X.append(x)
        y.append(_surface(x) + rng.normal(0, 0.4))
    for _ in range(n_blocks):
        p, acq = strategy.select_next(X, y, ts, rng=rng)
        X.append(float(p[0]))
        y.append(_surface(float(p[0])) + rng.normal(0, 0.4))
    return np.array(X), np.array(y)


def test_portfolio_concentrates_near_peak(ts):
    strat = PortfolioStrategy(random_state=0)
    X, y = _run(ts, strat, n_blocks=40)
    # the surface peaks at x = 1.0; a hedged run must spend most blocks near it
    assert np.abs(X[10:] - 1.0).mean() < 0.35
    assert y.mean() > 1.0


def test_portfolio_weights_shift_toward_exploiting_policies(ts):
    strat = PortfolioStrategy(random_state=1)
    _run(ts, strat, n_blocks=40)
    w = strat._weights()
    names = strat._names
    # on a stationary peaked surface the exploiting family (ucb/ei/kg/mes) must
    # outweigh the pure-exploration policies (bald/thompson)
    exploit = sum(w[names.index(n)] for n in ["ucb", "ei", "kg", "mes"])
    explore = sum(w[names.index(n)] for n in ["bald", "thompson"])
    assert exploit > explore


def test_portfolio_reproducible(ts):
    X1, y1 = _run(ts, PortfolioStrategy(random_state=7), n_blocks=25, seed=0)
    X2, y2 = _run(ts, PortfolioStrategy(random_state=7), n_blocks=25, seed=0)
    assert np.array_equal(X1, X2)


def test_portfolio_rejects_empty_policy_set():
    with pytest.raises(ValueError):
        PortfolioStrategy(policies={})


def test_portfolio_registered():
    s = get_strategy("portfolio")
    assert s.name == "portfolio"
    assert len(s.policies) == len(DEFAULT_POLICIES)
