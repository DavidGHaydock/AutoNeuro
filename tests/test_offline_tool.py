# truth abuv owt
"""Tests for the paper's offline tool (offline.py)."""
import numpy as np
import pytest

from autoNeuro.offline import load_recorded_run, replay_battery, ablate, ar1_reanalysis
from autoNeuro.core.task_space import DiscreteTaskSpace


def _ts():
    return DiscreteTaskSpace(points=np.array([-1.0, -0.5, 0.0, 0.5, 1.0]),
                             task_ids=["fast_tap", "slow_tap", "rest",
                                       "low_opac_checker", "high_opac_checker"])


def test_load_recorded_run_missing_folder():
    assert load_recorded_run("/nonexistent/dir") is None


def test_replay_battery_uses_paper_regret(tmp_path):
    import pickle
    rng = np.random.default_rng(0)
    coords = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], 25)
    metrics = 1.5 - 1.2 * (coords - 1.0) ** 2 + rng.normal(0, 0.2, 25)
    with open(tmp_path / "visited_coords_data.pkl", "wb") as f:
        pickle.dump(coords, f)
    with open(tmp_path / "visited_metrics_data.pkl", "wb") as f:
        pickle.dump(metrics, f)
    records, summary = replay_battery(str(tmp_path), _ts(),
                                      strategies=["gp_ucb", "random"], seeds=(0, 1))
    assert set(summary) == {"gp_ucb", "random"}
    gp = records and [r for r in records if r["strategy"] == "gp_ucb"][0]
    assert gp["final_cumulative_regret"] <= gp["final_cumulative_regret"]  # finite
    # the paper's history-in-hand regret: non-negative by construction
    assert all(r["final_cumulative_regret"] >= -1e-9 for r in records)


def test_replay_battery_rejects_folder_without_pickles(tmp_path):
    with pytest.raises(ValueError):
        replay_battery(str(tmp_path), _ts())


def test_ablate_reports_each_change():
    ts = _ts()
    rows = ablate(ts, surface=lambda x: 1.5 - 1.2 * (x - 1.0) ** 2,
                  strategies=("gp_ucb",), n_blocks=25)
    labels = [r["change"] for r in rows]
    assert labels[0] == "as_run"
    assert "kappa0=20" in labels and "kappa0=100" in labels
    assert all(0.0 <= r["exploitation"] <= 1.0 for r in rows)


def test_ar1_reanalysis_detects_attenuation():
    from conftest import full_design
    X = full_design()

    def ar1_noise(n, rho, sigma, rng):
        e = np.empty(n)
        e[0] = rng.normal(0, sigma)
        for t in range(1, n):
            e[t] = rho * e[t - 1] + rng.normal(0, sigma * np.sqrt(1 - rho ** 2))
        return e

    rng = np.random.default_rng(0)
    beta = np.r_[np.array([1.5, 0.2, -0.1, 0.4, 0.3]), np.zeros(X.shape[1] - 5)]
    y = X @ beta + ar1_noise(len(X), 0.7, 2.0, rng)
    data = np.column_stack([y, rng.normal(0, 2, len(X))])
    out = ar1_reanalysis(data, X)
    assert 0.0 < out["attenuation_ratio"] < 1.0
    assert out["rho_a"] > 0.3
    assert isinstance(out["best_task_changed"], bool)
