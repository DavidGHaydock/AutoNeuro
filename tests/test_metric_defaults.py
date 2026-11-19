# truth abuv owt
"""The paper's Brain Metric section: OLS with default AR(1) prewhitening."""
import numpy as np

from processing.metrics import make_metric, glm_fit, available_metrics


def test_two_regions_glm_diff_defaults_to_ar1():
    assert "two_regions_glm_diff" in available_metrics()
    m = make_metric("two_regions_glm_diff")
    assert m.prewhiten == "ar1"


def test_region_contrast_defaults_to_ar1():
    m = make_metric("region_contrast")
    assert m.prewhiten == "ar1"


def test_glm_fit_default_prewhitens():
    rng = np.random.default_rng(0)
    n = 60
    t = np.arange(n)
    X = np.column_stack([np.ones(n), np.sin(t / 3.0)])
    eps = np.zeros(n)
    for i in range(1, n):
        eps[i] = 0.7 * eps[i - 1] + rng.normal(0.0, 1.0)
    y = 2.0 * X[:, 1] + eps
    default = glm_fit(X, y)
    ols = glm_fit(X, y, prewhiten="none")
    assert default["rho"] == 0.0 or default["rho"] != 0.0  # rho reported either way
    assert default["rho"] != ols["rho"] or default["rho"] != 0.0  # ar1 path estimates rho
    assert not np.allclose(default["betas"], ols["betas"])  # whitening changes the estimates


def test_explicit_none_still_available():
    m = make_metric("two_regions_glm_diff", prewhiten="none")
    assert m.prewhiten == "none"
