import numpy as np
import pytest
from autoNeuro.search.strategies.botorch import SingleTaskGPBackend, FixedNoiseGPBackend, MultiTaskGPBackend


def _has_botorch():
    try:
        import torch  # noqa
        import botorch  # noqa
        import gpytorch  # noqa
        return True
    except ImportError:
        return False


def test_botorch_singletaskgp_fit():
    if not _has_botorch():
        pytest.skip("torch/botorch not installed")
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(12, 1))
    y = 1.5 - 1.2 * (X[:, 0] - 1.0) ** 2 + rng.normal(0, 0.3, size=12)
    b = SingleTaskGPBackend(seed=0)
    b.fit(X, y)
    post = b.posterior(np.linspace(-1, 1, 5).reshape(-1, 1))
    assert np.isfinite(post.mean).all() and (np.asarray(post.variance) >= 0).all()
    assert "botorch" in b.state()["backend"]


def test_botorch_graceful_degradation():
    if _has_botorch():
        pytest.skip("torch/botorch installed - degradation path not exercised")
    with pytest.raises(ImportError, match="BoTorch backends require torch"):
        SingleTaskGPBackend().fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ImportError, match="BoTorch backends require torch"):
        MultiTaskGPBackend().fit([[0.0], [1.0]], [0.0, 1.0])


def test_fixednoisegp_sklearn():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(10, 1))
    y = np.sin(3 * X[:, 0]) + rng.normal(0, 0.5, size=10)
    y_var = np.linspace(0.1, 0.9, 10)  # heteroscedastic (heteroscedastic noise)
    b = FixedNoiseGPBackend()
    b.fit(X, y, y_var=y_var)
    post = b.posterior(np.linspace(-1, 1, 7).reshape(-1, 1))
    assert np.isfinite(post.mean).all() and (post.variance >= 0).all()
