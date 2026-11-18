# truth abuv owt
"""Tests for the sequential AR(1)-noise Kalman GLM metric — roadmap A2.4."""
import numpy as np
import pytest

from autoNeuro.processing.metrics import get_metric
from conftest import full_design


def ar1_noise(n, rho, sigma, rng):
    e = np.empty(n)
    e[0] = rng.normal(0, sigma)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + rng.normal(0, sigma * np.sqrt(1 - rho ** 2))
    return e


def test_kalman_recovers_betas_under_ar1_noise():
    """With strongly autocorrelated noise the Kalman betas stay accurate."""
    X = full_design()
    rng = np.random.default_rng(0)
    beta = np.r_[np.array([1.0, 2.0, -1.0, 0.5, 0.8]), np.zeros(X.shape[1] - 5)]
    y = X @ beta + ar1_noise(len(X), rho=0.8, sigma=1.0, rng=rng)
    m = get_metric("two_regions_glm_kalman", region_order="cminusf")
    z, _, aux = m.compute(np.column_stack([y, rng.normal(0, 1, len(X))]), X)
    assert len(z) == 5
    assert np.isfinite(z).all()
    # the two strongest tasks (indices 0, 1) dominate the z-scores
    assert z[0] == max(z) or z[1] == max(z)
    assert aux["rho_a"] > 0.5  # the filter detected the autocorrelation


def test_kalman_deflates_ols_variance_inflation():
    """OLS t-stats are inflated under AR(1) noise; the Kalman z-scores are smaller."""
    X = full_design()
    rng = np.random.default_rng(1)
    beta = np.r_[np.array([1.5, 0.2, -0.1, 0.4, 0.3]), np.zeros(X.shape[1] - 5)]
    y = X @ beta + ar1_noise(len(X), rho=0.7, sigma=2.0, rng=rng)
    data = np.column_stack([y, rng.normal(0, 2, len(X))])
    z_ols, _, _ = get_metric("two_regions_glm_diff").compute(data, X)
    z_kal, _, aux = get_metric("two_regions_glm_kalman").compute(data, X)
    # the same block ordering, but the Kalman z-scores are attenuated
    assert np.corrcoef(z_ols, z_kal)[0, 1] > 0.7
    assert np.abs(z_kal).mean() < np.abs(z_ols).mean()
    assert aux["rho_a"] > 0.3


def test_kalman_reduces_to_ols_on_white_noise():
    """With white noise the filter (rho ~ 0) agrees closely with OLS z-scores."""
    X = full_design()
    rng = np.random.default_rng(2)
    beta = np.r_[np.array([1.0, -0.5, 0.2, 0.1, 0.9]), np.zeros(X.shape[1] - 5)]
    y = X @ beta + rng.normal(0, 1.5, len(X))
    data = np.column_stack([y, rng.normal(0, 1.5, len(X))])
    z_ols, _, _ = get_metric("two_regions_glm_diff").compute(data, X)
    z_kal, _, aux = get_metric("two_regions_glm_kalman").compute(data, X)
    assert np.corrcoef(z_ols, z_kal)[0, 1] > 0.95
    assert abs(aux["rho_a"]) < 0.4


def test_direction_mirror():
    X = full_design()
    rng = np.random.default_rng(3)
    data = np.column_stack([rng.normal(0, 3, len(X)), rng.normal(0, 3, len(X))])
    v_cf, *_ = get_metric("two_regions_glm_kalman", region_order="cminusf").compute(data, X)
    v_fc, *_ = get_metric("two_regions_glm_kalman", region_order="fminusc").compute(data, X)
    assert np.allclose(v_cf, -v_fc, atol=1e-9)


def test_registry_entry():
    m = get_metric("two_regions_glm_kalman")
    assert m.name == "two_regions_glm_kalman"
    with pytest.raises(ValueError):
        get_metric("no_such_metric")
