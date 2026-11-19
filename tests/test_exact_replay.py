from pathlib import Path

import numpy as np
import pytest

from research.benchmark import RecordedRun, list_recorded_runs
from agent.agent import gp_ucb_decision, PAPER_GP_SETTINGS

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = REPO_ROOT / "research" / "recorded_runs"
FEB_RUNS = sorted(p for p in list_recorded_runs(RUNS_ROOT) if "2026-02" in str(p))
MAR_RUNS = sorted(p for p in list_recorded_runs(RUNS_ROOT) if "2026-03" in str(p))


def test_eleven_runs_found():
    assert len(FEB_RUNS) == 8
    assert len(MAR_RUNS) == 3


@pytest.mark.parametrize("run_dir", FEB_RUNS, ids=lambda p: p.name)
def test_task_space_matches_recorded_coordinates(run_dir):
    run = RecordedRun(run_dir)
    for coord, task in zip(run.visited_coords, run.task_sequence):
        assert run.space.task_at(coord) == task


@pytest.mark.parametrize("run_dir", FEB_RUNS, ids=lambda p: p.name)
def test_metric_sign_inferred_consistently(run_dir):
    run = RecordedRun(run_dir)
    final = run.metrics_at_block(run.n_blocks_with_metric)
    np.testing.assert_allclose(final, run.visited_metrics, atol=1e-9)


@pytest.mark.parametrize("run_dir", FEB_RUNS, ids=lambda p: p.name)
def test_feb_runs_reproduce_every_decision(run_dir):
    run = RecordedRun(run_dir)
    assert run.decisions, "no agent decisions recorded"
    for B, rec in run.decisions.items():
        X = run.visited_coords[:B]
        y = run.metrics_at_block(B)
        idx, info = gp_ucb_decision(X, y, run.space.coordinates, **PAPER_GP_SETTINGS)
        assert run.space.task_ids[idx] == rec["optimum"]["discrete_task_id"], f"block {B}"
        assert info["kappa"] == pytest.approx(rec["acquisition"]["kappa"], abs=1e-9)
        np.testing.assert_allclose(info["mu"], rec["predictions"]["mu"], atol=1e-9)
        np.testing.assert_allclose(info["sigma"], rec["predictions"]["sigma"], atol=1e-9)
        np.testing.assert_allclose(info["theta"], rec["kernel"]["theta"], atol=1e-9)


@pytest.mark.parametrize("run_dir", MAR_RUNS, ids=lambda p: p.name)
def test_mar_runs_report_only(run_dir):
    """Settings for the March runs were not committed; record how far the paper settings get."""
    run = RecordedRun(run_dir)
    hits = 0
    for B, rec in run.decisions.items():
        idx, _ = gp_ucb_decision(run.visited_coords[:B], run.metrics_at_block(B),
                                 run.space.coordinates, **PAPER_GP_SETTINGS)
        hits += run.space.task_ids[idx] == rec["optimum"]["discrete_task_id"]
    print(f"{run_dir.name}: {hits}/{len(run.decisions)} decisions match paper settings; {run.notes}")
    assert len(run.decisions) > 0
