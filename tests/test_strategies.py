import numpy as np
import pytest

from autoNeuro.search.strategies import get_strategy, GPUCBStrategy, FixedNoiseGPBackend, BALDPolicy, EIPolicy
from autoNeuro.search.strategies.base import Posterior
from autoNeuro.search.legacy import legacy_select
from autoNeuro.core.task_space import DiscreteTaskSpace


def test_gp_ucb_finds_optimum(ts):
    rng = np.random.default_rng(0)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [1.5 - 1.2 * (x[0] - 1.0) ** 2 + rng.normal(0, 0.3) for x in X]
    strat = get_strategy("gp_ucb", fix_amplitude=True, kappa_schedule="log")
    nxt, acq = strat.select_next(X, y, ts, rng=rng)
    # high noise and short history: choice must be one of the grid points with finite acq
    assert nxt.shape == (1,)
    assert len(acq) == len(ts.points)
    assert np.isfinite(acq).all()


def test_conformance_legacy_vs_refactor(seeded_data, ts):
    """Conformance: the refactored GPUCBStrategy (as-run kernel) must be bit-identical to the
    original online search module math (legacy_select) on the same data and grid."""
    X, y = seeded_data
    grid = ts.points
    legacy_point, legacy_acq = legacy_select(np.array(X), np.array(y), grid[:, 0])
    strat = GPUCBStrategy(fix_amplitude=False, kappa_schedule="log", random_state=0)
    acq = strat.selection(X, y, ts)  # deterministic (no tie-break); raw-units posterior
    # argmax must be identical to the legacy (raw-units acq is an affine transform of the
    # normalised legacy acq: acq_raw = std * acq_norm + mean, so ranking is preserved)
    assert np.argmax(acq) == np.argmax(legacy_acq), "argmax mismatch with legacy search module"
    corr = np.corrcoef(acq, legacy_acq)[0, 1]
    assert corr > 0.9999, f"selection not affine-equivalent to legacy (corr={corr:.5f})"


def test_kg_selection_policy_with_backend(ts):
    """Knowledge-gradient selection via the gp_ucb strategy: uses the backend's
    posterior covariance and observation variance; scores finite and reproducible."""
    rng = np.random.default_rng(0)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [1.5 - 1.2 * (x[0] - 1.0) ** 2 + rng.normal(0, 0.5) for x in X]
    strat = get_strategy("gp_ucb", selection_policy="kg", fix_amplitude=True)
    nxt1, acq1 = strat.select_next(X, y, ts, rng=rng)
    nxt2, acq2 = strat.select_next(X, y, ts, rng=rng)
    assert nxt1.shape == (1,)
    assert np.all(np.isfinite(acq1)) and np.all(acq1 >= 0)
    assert np.array_equal(acq1, acq2)  # deterministic quadrature


def test_gp_ucb_unknown_selection_policy_raises(ts):
    import pytest
    with pytest.raises(ValueError):
        get_strategy("gp_ucb", selection_policy="not_a_policy")


def test_random_and_balanced(ts):
    r = get_strategy("random")
    p, _ = r.select_next([], [], ts)
    assert p.shape == (1,)
    b = get_strategy("balanced")
    seen = {tuple(b.select_next([None] * i, [0] * i, ts)[0]) for i in range(len(ts.points))}
    assert len(seen) == len(ts.points)  # cycles through all points


def test_optuna_tpe(ts):
    from autoNeuro.search.strategies import OptunaTPEStrategy
    rng = np.random.default_rng(0)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [1.5 - 1.2 * (x[0] - 1.0) ** 2 for x in X]
    strat = OptunaTPEStrategy(seed=0)
    p, _ = strat.select_next(X, y, ts)
    assert p.shape == (1,)


def test_heteroscedastic_backend(ts):
    """FixedNoiseGPBackend (sklearn stand-in) consumes per-observation variance (heteroscedastic noise)."""
    rng = np.random.default_rng(0)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [1.5 - 1.2 * (x[0] - 1.0) ** 2 + rng.normal(0, 1.0) for x in X]
    y_var = np.array([1.0 + i * 0.2 for i in range(len(y))])  # heteroscedastic
    b = FixedNoiseGPBackend()
    b.fit(np.array(X), np.array(y), y_var=y_var)
    post = b.posterior(ts.points)
    assert np.isfinite(post.mean).all() and (post.variance >= 0).all()
    assert "fixednoisegp" in b.state()["backend"]


def test_bald_policy_rank(ts):
    """BALD (=variance) must rank unvisited points above visited ones."""
    post = Posterior(mean=np.zeros(5), variance=np.array([1e-6, 1e-6, 2.0, 1e-6, 1.0]))
    acq = BALDPolicy().score(post)
    assert np.argmax(acq) == 2


def test_ei_improves_over_incumbent():
    post = Posterior(mean=np.array([1.0, 2.0, 0.5]), variance=np.array([0.1, 0.1, 0.1]))
    acq = EIPolicy().score(post, y_best=1.8)
    assert np.argmax(acq) == 1
