# truth abuv owt
"""Tests for the functional deep surrogate (bootstrap-ensemble MLP)."""
import numpy as np

from autoNeuro.search.strategies import get_strategy
from autoNeuro.search.strategies.deep import EnsembleMLPBackend


def _surface(x):
    return 1.5 - 1.2 * (x - 1.0) ** 2


def test_backend_posterior_shape_and_state():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, 30)
    y = _surface(X) + rng.normal(0, 0.1, 30)
    backend = EnsembleMLPBackend(n_models=3)
    backend.fit(X, y)
    post = backend.posterior(np.linspace(-1, 1, 20))
    assert post.mean.shape == (20,)
    assert np.all(post.variance > 0)
    assert backend.state()["backend"] == "ensemble_mlp"


def test_deep_strategy_finds_the_peak():
    from autoNeuro.benchmark import BenchmarkEngine
    from autoNeuro.core.task_space import DiscreteTaskSpace
    ts = DiscreteTaskSpace(points=np.array([-1.0, -0.5, 0.0, 0.5, 1.0]),
                           task_ids=["a", "b", "c", "d", "e"])
    engine = BenchmarkEngine(ts, surface=_surface, noise_sd=0.1,
                             strategy_names=["deep_mlp", "random"], seeds=(0, 1), burn_in=5)
    records = engine.run(n_blocks=25)
    by = {}
    for r in records:
        by.setdefault(r["strategy"], []).append(r)
    deep = np.mean([r["final_cumulative_regret"] for r in by["deep_mlp"]])
    rnd = np.mean([r["final_cumulative_regret"] for r in by["random"]])
    assert deep < rnd


def test_reproducible():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, 25)
    y = _surface(X) + rng.normal(0, 0.2, 25)
    b1, b2 = EnsembleMLPBackend(n_models=3, seed=7), EnsembleMLPBackend(n_models=3, seed=7)
    b1.fit(X, y)
    b2.fit(X, y)
    assert np.allclose(b1.posterior(np.array([0.3, 0.8])).mean,
                       b2.posterior(np.array([0.3, 0.8])).mean)


def test_registry():
    s = get_strategy("deep_mlp")
    assert s.name == "deep_mlp"
