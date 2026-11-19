# truth abuv owt
"""Tests for the replay player: capture parity, endpoint determinism, schema."""
import numpy as np
import pytest

from console.server import Console
from research.benchmark import (PAPER_BURN_IN, PAPER_SPACE, Replay, RecordedRun,
                                build_agent, list_recorded_runs, simulate_session)
from core.experiment import DiscreteSpace

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
RUN = sorted(list_recorded_runs(REPO / "research" / "recorded_runs"))[0]


def _episode(capture):
    space = DiscreteSpace.from_summary(PAPER_SPACE)
    source = Replay(RecordedRun(RUN))
    agent = build_agent("gp", acquisition="ei")
    return simulate_session(agent, source, space, 9, PAPER_BURN_IN, seed=0,
                            label="gp", capture_state=capture)


def test_capture_state_is_parity_with_plain_run():
    plain = _episode(capture=False)
    captured = _episode(capture=True)
    for col in ("arm", "reward", "regret", "cum_regret"):
        np.testing.assert_allclose(plain[col], captured[col])
    # decision_seconds is wall-clock timing: not deterministic, but zero for burn-in
    np.testing.assert_allclose(plain["decision_seconds"][:5], 0.0)
    np.testing.assert_allclose(captured["decision_seconds"][:5], 0.0)
    assert (captured["decision_seconds"][5:] > 0).all()
    assert "state" not in plain.columns
    assert "state" in captured.columns


def test_states_captured_only_for_agent_driven_blocks():
    captured = _episode(capture=True)
    states = list(captured["state"])
    assert all(s is None for s in states[:len(PAPER_BURN_IN)])
    assert all(s is not None for s in states[len(PAPER_BURN_IN):])
    assert captured["state"].iloc[len(PAPER_BURN_IN)]["agent"] == "gp"


def test_console_replay_is_deterministic_and_matches_engine():
    console = Console(repo=REPO)
    r1 = console.replay(str(RUN.relative_to(REPO)), {"name": "gp", "params": {"acquisition": "ei"}}, None, 9, 0)
    r2 = console.replay(str(RUN.relative_to(REPO)), {"name": "gp", "params": {"acquisition": "ei"}}, None, 9, 0)
    # deterministic apart from decision_ms (wall-clock timing)
    stripped = lambda r: {k: v for k, v in r.items() if k != "blocks"} | {
        "blocks": [{k: v for k, v in b.items() if k != "decision_ms"} for b in r["blocks"]]}
    assert stripped(r1) == stripped(r2)
    captured = _episode(capture=True)
    space = DiscreteSpace.from_summary(PAPER_SPACE)
    for b, row in zip(r1["blocks"], captured.itertuples()):
        assert b["task"] == space.task_ids[int(row.arm)]
        assert b["value"] == pytest.approx(float(row.reward))
    assert [b["task"] for b in r1["blocks"][:5]] == PAPER_BURN_IN
    assert all(b["state"] is None for b in r1["blocks"][:5])
    assert r1["blocks"][5]["state"]["kind"] == "gp"
    assert r1["blocks"][5]["state"]["acquisition"] == "EI"
    assert r1["blocks"][5]["state"]["next"] == r1["blocks"][5]["task"]


def test_console_replay_bandit_state_kind():
    console = Console(repo=REPO)
    r = console.replay(str(RUN.relative_to(REPO)), {"name": "bandit", "params": {"policy": "ucb1"}}, None, 9, 0)
    assert r["blocks"][5]["state"]["kind"] == "bandit"
    assert r["blocks"][5]["state"]["next"] in [t["task"] for t in r["space"]["tasks"]]


def test_console_replay_rejects_bad_burn_in():
    console = Console(repo=REPO)
    with pytest.raises(ValueError, match="burn-in tasks not in the space"):
        console.replay(str(RUN.relative_to(REPO)), {"name": "gp", "params": {}}, ["not_a_task"], 9, 0)


def test_replay_runs_lists_recorded_runs():
    console = Console(repo=REPO)
    runs = console.replay_runs()
    assert len(runs) >= 8
    assert all(r["n_blocks"] > 0 for r in runs)
    assert any("2026-02-09" in r["folder"] for r in runs)
