import numpy as np
import pytest
from autoNeuro.processing.metrics import get_metric
from conftest import full_design


def test_two_regions_reproduces_ols():
    X = full_design()
    rng = np.random.default_rng(0)
    beta_a = np.r_[np.array([1.0, 2.0, -1.0, 0.5, 0.8]), np.zeros(X.shape[1] - 5)]
    beta_b = np.r_[np.array([0.2, 0.3, 0.1, 0.4, 0.5]), np.zeros(X.shape[1] - 5)]
    data = np.column_stack([X @ beta_a + rng.normal(0, 2, len(X)),
                            X @ beta_b + rng.normal(0, 2, len(X))])
    m = get_metric("two_regions_glm_diff", region_order="cminusf")
    val, _, aux = m.compute(data, X)
    assert len(val) == 5
    assert np.isfinite(val).all()
    # region A (parcel 1) has stronger task betas -> z1 - z2 positive for blocks 0-1
    assert val[0] > 0 and val[1] > 0


def test_direction_mirror():
    X = full_design()
    rng = np.random.default_rng(0)
    data = np.column_stack([rng.normal(0, 3, len(X)), rng.normal(0, 3, len(X))])
    v_cf, *_ = get_metric("two_regions_glm_diff", region_order="cminusf").compute(data, X)
    v_fc, *_ = get_metric("two_regions_glm_diff", region_order="fminusc").compute(data, X)
    assert np.allclose(v_cf, -v_fc, atol=1e-9)


def test_glm_contrast_equals_two_regions():
    X = full_design()
    rng = np.random.default_rng(0)
    data = np.column_stack([rng.normal(0, 3, len(X)), rng.normal(0, 3, len(X))])
    v_cf, *_ = get_metric("two_regions_glm_diff", region_order="cminusf").compute(data, X)
    v_gc, *_ = get_metric("glm_contrast", region_weights=[1.0, -1.0]).compute(data, X)
    assert np.allclose(v_cf, v_gc, atol=1e-9)


def test_decoding_and_rsa():
    X = full_design()
    rng = np.random.default_rng(0)
    n = len(X)
    data = np.column_stack([rng.normal(0, 1, n), rng.normal(0, 1, n)])
    labels = ["a", "b", "a", "b", "a"]
    val, _, aux = get_metric("decoding_accuracy", n_burn_in=3).compute(data, X,
                                                                       meta={"block_labels": labels})
    assert 0.0 <= val <= 1.0
    val2, _, _ = get_metric("rsa_dissimilarity").compute(data, X, meta={"block_labels": labels})
    assert isinstance(val2, float)


def test_behavioral():
    val, _, _ = get_metric("behavioral_accuracy").compute(None, None, meta={"correct": [1, 1, 0]})
    assert val == pytest.approx(2 / 3)
