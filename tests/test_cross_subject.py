# truth abuv owt
"""Tests for the cross-subject consistency review — roadmap B6."""
import numpy as np

from autoNeuro.search.cross_subject import leave_one_subject_out, run_drift


def _make_records(n_subjects=3, n_blocks=24, seed=0):
    rng = np.random.default_rng(seed)
    task_set = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    subjects, coords, metrics = [], [], []
    for s in range(n_subjects):
        offset = 0.4 * s            # subject-specific level
        for _ in range(n_blocks):
            x = rng.choice(task_set)
            subjects.append(f"sub-{s}")
            coords.append(float(x))
            metrics.append(1.5 - 1.2 * (x - 1.0) ** 2 + offset + rng.normal(0, 0.3))
    return np.array(subjects), np.array(coords), np.array(metrics), task_set


def test_lso_recovers_shared_shape():
    subjects, coords, metrics, task_set = _make_records()
    out = leave_one_subject_out(subjects, coords, metrics, task_set)
    assert out["summary"]["n_subjects"] == 3
    # the shared quadratic shape transfers well across subjects
    assert out["summary"]["mean_corr"] > 0.7
    assert out["summary"]["mean_rmse"] < 0.6


def test_lso_reports_every_fold():
    subjects, coords, metrics, task_set = _make_records()
    out = leave_one_subject_out(subjects, coords, metrics, task_set)
    assert set(out["folds"]) == {"sub-0", "sub-1", "sub-2"}
    assert all(set(f) == {"n_blocks", "corr", "rmse"} for f in out["folds"].values())


def test_run_drift_detects_trend():
    t = np.arange(60, dtype=float)
    y = 0.05 * t + np.random.default_rng(0).normal(0, 0.1, 60)
    out = run_drift(np.zeros(60), y)
    assert out["trend_slope"] > 0.03
    assert out["time_corr"] > 0.7
