# truth abuv owt
"""Tests for the four metrics completing the paper's built-in suite."""
import numpy as np
import pytest

from autoNeuro.processing.metrics import get_metric
from conftest import full_design


def test_percent_signal_change_vs_baseline():
    X = full_design()
    rng = np.random.default_rng(0)
    baseline, elevated = 100.0, 110.0
    y = np.full(len(X), baseline)
    # elevate the second block's spans by 10%
    for a, b in [(24, 38)]:
        y[a:b] = elevated
    m = get_metric("percent_signal_change")
    psc, _, aux = m.compute(np.column_stack([y]), X)
    assert abs(psc[0]) < 1e-6          # baseline block -> 0 %
    assert abs(psc[1] - 10.0) < 0.5    # second block -> ~10 %


def test_pair_correlation_recovers_block_coupling():
    X = full_design()
    rng = np.random.default_rng(1)
    ra = rng.normal(0, 1, len(X))
    blocks = []
    col = X[:, 0]
    active = col > 1e-9
    starts = np.where(active & ~np.roll(active, 1))[0]
    ends = np.where(active & ~np.roll(active, -1))[0] + 1
    block_means = np.linspace(-1, 1, len(starts))
    rb = np.zeros_like(ra)
    for k, (a, b) in enumerate(zip(starts, ends)):
        rb[a:b] = block_means[k] * 0.5
        ra[a:b] = block_means[k]
    m = get_metric("pair_correlation")
    r, _, _ = m.compute(np.column_stack([ra, rb]), X)
    assert r > 0.9


def test_dysco_entropy_bounds():
    X = full_design()
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1, len(X))
    m = get_metric("dysco_entropy")
    ent, _, _ = m.compute(np.column_stack([y]), X)
    assert len(ent) == 5
    assert np.all(ent >= 0) and np.all(np.isfinite(ent))
    # entropy of white noise within a block is close to the uniform maximum
    # log(n_vols-1): strictly positive, comfortably below log(14)
    assert ent.max() > 0.5


def test_weighted_sum_combines_metrics():
    X = full_design()
    rng = np.random.default_rng(3)
    y = rng.normal(0, 1, len(X))
    from autoNeuro.processing.metrics.extra_metrics import PercentSignalChange, WeightedSum
    psc = PercentSignalChange()
    ws = WeightedSum([(psc, 2.0), (psc, 3.0)])
    val, _, _ = ws.compute(np.column_stack([y]), X)
    single, _, _ = psc.compute(np.column_stack([y]), X)
    assert np.allclose(val, 5.0 * single)


def test_registry_exposes_the_four():
    for name in ["percent_signal_change", "pair_correlation", "dysco_entropy"]:
        assert get_metric(name).name == name
    ws = get_metric("weighted_sum", components=[])
    assert ws.name == "weighted_sum"


def test_behavioural_variants():
    from autoNeuro.processing.metrics import get_metric
    X = full_design()
    meta = {"hits": [0.9, 0.8], "false_alarms": [0.1, 0.2],
            "taps": [10, 20], "block_duration": [10.0, 10.0]}
    dp, _, _ = get_metric("behavioral_d_prime").compute(None, X, meta=meta)
    tr, _, _ = get_metric("behavioral_tap_rate").compute(None, X, meta=meta)
    assert dp > 1.0
    assert abs(tr - 1.5) < 1e-9
