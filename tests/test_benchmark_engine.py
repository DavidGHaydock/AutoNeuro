# truth abuv owt
"""Tests for the offline benchmarking engine."""
import numpy as np

from autoNeuro.benchmark import BenchmarkEngine
from autoNeuro.core.task_space import DiscreteTaskSpace


def _ts():
    return DiscreteTaskSpace(points=np.array([-1.0, -0.5, 0.0, 0.5, 1.0]),
                             task_ids=["a", "b", "c", "d", "e"])


def _surface(x):
    return 1.5 - 1.2 * (x - 1.0) ** 2


def test_adaptive_strategy_beats_baselines():
    engine = BenchmarkEngine(_ts(), surface=_surface, noise_sd=0.2,
                             strategy_names=["gp_ucb", "random", "balanced"],
                             seeds=(0, 1, 2), burn_in=5)
    records = engine.run(n_blocks=30)
    by_name = {}
    for r in records:
        by_name.setdefault(r["strategy"], []).append(r)
    gp = np.mean([r["final_cumulative_regret"] for r in by_name["gp_ucb"]])
    rnd = np.mean([r["final_cumulative_regret"] for r in by_name["random"]])
    assert gp < rnd
    assert np.mean([r["on_best_fraction"] for r in by_name["gp_ucb"]]) > 0.4


def test_replay_environment():
    vals = np.array([0.0, 0.2, 0.5, 0.8, 1.3])   # recorded per-task values
    engine = BenchmarkEngine(_ts(), replay_values=vals,
                             strategy_names=["gp_ucb", "balanced"], seeds=(0,), burn_in=5)
    records = engine.run(n_blocks=20)
    assert len(records) == 2
    assert all(np.isfinite(r["final_cumulative_regret"]) for r in records)


def test_reproducible_with_fixed_seeds():
    e1 = BenchmarkEngine(_ts(), surface=_surface, noise_sd=0.1,
                         strategy_names=["gp_ucb"], seeds=(0, 1), burn_in=5)
    r1 = e1.run(n_blocks=25)
    r2 = e1.run(n_blocks=25)
    assert [r["final_cumulative_regret"] for r in r1] == [r["final_cumulative_regret"] for r in r2]


def test_record_schema():
    engine = BenchmarkEngine(_ts(), surface=_surface, seeds=(0,), burn_in=5)
    rec = engine.run(n_blocks=20)[0]
    assert set(rec) == {"strategy", "seed", "final_cumulative_regret",
                        "on_best_fraction", "mean_y", "trajectory", "record_dir",
                        "mean_rank"}


def test_validation():
    import pytest
    with pytest.raises(ValueError):
        BenchmarkEngine(_ts())
    with pytest.raises(ValueError):
        BenchmarkEngine(_ts(), replay_values=np.array([1.0, 2.0]))
