"""Tests for heteroscedastic (per-observation noise) wiring — roadmap A2.1."""
import json
import os

import numpy as np

from autoNeuro.search.strategies import get_strategy
from autoNeuro.search.strategies.botorch import FixedNoiseGPBackend
from autoNeuro.core.config import Config
from autoNeuro.search import SearchModule


def test_gp_fixednoise_forwards_y_var_to_alpha(ts):
    rng = np.random.default_rng(0)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [1.5 - 1.2 * (x[0] - 1.0) ** 2 + rng.normal(0, 0.5) for x in X]
    y_var = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    strat = get_strategy("gp_fixednoise")
    nxt, acq = strat.select_next(X, y, ts, rng=rng, y_var=y_var)
    assert nxt.shape == (1,)
    assert np.all(np.isfinite(acq))
    assert np.allclose(np.asarray(strat.backend._sk.alpha, float), y_var)


def test_fixednoise_posterior_reflects_observation_noise(ts):
    """A block observed with huge noise must keep more posterior uncertainty."""
    rng = np.random.default_rng(1)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [float(i) for i in range(5)]
    y_var = np.array([1e-9] * 4 + [100.0])  # last block is very noisy
    backend = FixedNoiseGPBackend()
    backend.fit(np.array(X), np.array(y), y_var=y_var)
    post = backend.posterior(ts.points)
    noisy = int(np.argmin(np.sum((ts.points - np.asarray(X)[-1]) ** 2, axis=-1)))
    assert post.variance[noisy] > post.variance.max() * 0.5 or post.variance[noisy] > 1.0
    assert post.variance[noisy] > np.median(post.variance)


def test_search_module_forwards_y_var_and_records_it(ts, tmp_path):
    rng = np.random.default_rng(2)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [1.5 - 1.2 * (x[0] - 1.0) ** 2 + rng.normal(0, 0.5) for x in X]
    y_var = np.linspace(0.1, 0.5, len(y))
    sm = SearchModule(Config(search_strategy="gp_fixednoise"))
    task_id = sm.select_next_task(X, y, ts, save_path=str(tmp_path), rng=rng, y_var=y_var)
    assert task_id in ts.task_ids
    records = [f for f in os.listdir(tmp_path) if f.startswith("decision_block")]
    assert records
    with open(os.path.join(tmp_path, sorted(records)[-1])) as f:
        rec = json.load(f)
    assert rec["observation_variances"] is not None
    assert np.allclose(rec["observation_variances"], y_var)


def test_random_and_optuna_accept_y_var(ts):
    rng = np.random.default_rng(0)
    X = list(ts.points[rng.choice(len(ts.points), size=5, replace=False)])
    y = [float(i) for i in range(5)]
    for name in ("random", "optuna_tpe"):
        strat = get_strategy(name, seed=0)
        nxt, _ = strat.select_next(X, y, ts, rng=rng, y_var=np.ones(len(y)))
        assert nxt.shape == (1,)
