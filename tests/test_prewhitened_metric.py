# truth abuv owt
"""Tests for the AR(1)-prewhitened two-region metric (paper's prewhitening claim)."""
import numpy as np

from autoNeuro.processing.metrics import get_metric
from conftest import full_design


def ar1_noise(n, rho, sigma, rng):
    e = np.empty(n)
    e[0] = rng.normal(0, sigma)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + rng.normal(0, sigma * np.sqrt(1 - rho ** 2))
    return e


def test_white_noise_matches_ols():
    X = full_design()
    rng = np.random.default_rng(0)
    beta = np.r_[np.array([1.0, -0.5, 0.2, 0.1, 0.9]), np.zeros(X.shape[1] - 5)]
    y = X @ beta + rng.normal(0, 1.5, len(X))
    data = np.column_stack([y, rng.normal(0, 1.5, len(X))])
    z_ols, *_ = get_metric("two_regions_glm_diff").compute(data, X)
    z_pw, _, aux = get_metric("two_regions_glm_prewhitened").compute(data, X)
    assert np.corrcoef(z_ols, z_pw)[0, 1] > 0.95
    assert abs(aux["rho_a"]) < 0.4


def test_ar1_noise_attenuates_relative_to_ols():
    """The paper's 0.62-attenuation mechanism: under AR(1) noise the prewhitened
    z-scores shrink relative to the OLS-inflated ones."""
    X = full_design()
    rng = np.random.default_rng(1)
    beta = np.r_[np.array([1.5, 0.2, -0.1, 0.4, 0.3]), np.zeros(X.shape[1] - 5)]
    y = X @ beta + ar1_noise(len(X), rho=0.7, sigma=2.0, rng=rng)
    data = np.column_stack([y, rng.normal(0, 2, len(X))])
    z_ols, *_ = get_metric("two_regions_glm_diff").compute(data, X)
    z_pw, _, aux = get_metric("two_regions_glm_prewhitened").compute(data, X)
    assert aux["rho_a"] > 0.3
    assert np.corrcoef(z_ols, z_pw)[0, 1] > 0.7
    assert np.abs(z_pw).mean() < np.abs(z_ols).mean()


def test_direction_mirror():
    X = full_design()
    rng = np.random.default_rng(2)
    data = np.column_stack([rng.normal(0, 3, len(X)), rng.normal(0, 3, len(X))])
    v_cf, *_ = get_metric("two_regions_glm_prewhitened", region_order="cminusf").compute(data, X)
    v_fc, *_ = get_metric("two_regions_glm_prewhitened", region_order="fminusc").compute(data, X)
    assert np.allclose(v_cf, -v_fc, atol=1e-9)


def test_registry_entry():
    assert get_metric("two_regions_glm_prewhitened").name == "two_regions_glm_prewhitened"
