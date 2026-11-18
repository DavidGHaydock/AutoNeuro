# truth abuv owt
"""Tests for the block-level outlier veto — roadmap A2.3 (partial)."""
import numpy as np

from autoNeuro.search.robust import mad_veto, qc_veto, veto_outliers


def test_mad_veto_removes_gross_outlier():
    rng = np.random.default_rng(0)
    y = np.r_[rng.normal(0.0, 0.5, 40), [25.0, -30.0]]
    mask = mad_veto(y, k=3.0)
    assert (~mask).sum() == 2
    assert mask[:-2].all()


def test_mad_veto_keeps_clean_stream():
    y = 0.05 * np.sin(np.linspace(0, 4 * np.pi, 100))   # tight deterministic spread
    assert mad_veto(y, k=3.0).all()


def test_qc_veto_drops_reject_verdicts():
    verdicts = ["accept", "reject", "accept", "reject", "accept"]
    assert qc_veto(verdicts).tolist() == [True, False, True, False, True]


def test_veto_outliers_reports_and_filters():
    rng = np.random.default_rng(2)
    X = np.arange(30, dtype=float).reshape(-1, 1)
    y = rng.normal(1.0, 0.3, 30)
    y[7] = 40.0
    Xk, yk, yvk, mask, report = veto_outliers(X, y, y_var=np.ones(30), k=3.0)
    assert report == {"n_before": 30, "n_kept": 29, "vetoed": 1, "k": 3.0}
    assert 40.0 not in yk
    assert len(yvk) == 29
    assert mask.sum() == 29


def test_veto_with_qc_combines_both_rules():
    y = 0.05 * np.sin(np.linspace(0, np.pi, 20))   # deterministic: only the QC rule fires
    verdicts = ["accept"] * 20
    verdicts[3] = "reject"
    _, _, _, mask, report = veto_outliers(np.arange(20, dtype=float).reshape(-1, 1),
                                          y, block_verdicts=verdicts, k=3.0)
    assert report["vetoed"] == 1
    assert mask[3] == False
