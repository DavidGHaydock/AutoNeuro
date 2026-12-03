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


# ---------------------------------------------------------------- synthetic envs
def test_console_replay_synthetic_curve():
    console = Console(repo=REPO)
    r = console.replay(None, {"name": "gp", "params": {"acquisition": "ucb"}}, None, 12, 0,
                       env={"kind": "synthetic", "curve": "peaked"})
    assert r["env"]["kind"] == "synthetic" and r["env"]["curve"] == "peaked"
    assert r["n_blocks"] == 12
    assert len(r["space"]["tasks"]) == 5
    assert r["blocks"][5]["state"]["kind"] == "gp"
    # burn-in defaulted to the first five space tasks
    assert len(r["burn_in"]) == 5
    r2 = console.replay(None, {"name": "gp", "params": {"acquisition": "ucb"}}, None, 12, 0,
                        env={"kind": "synthetic", "curve": "peaked"})
    assert [b["task"] for b in r["blocks"]] == [b["task"] for b in r2["blocks"]]


def test_console_replay_synthetic_ramp_and_flat_exist():
    console = Console(repo=REPO)
    for curve in ("ramp", "flat"):
        r = console.replay(None, {"name": "random"}, None, 8, 1, env={"kind": "synthetic", "curve": curve})
        assert r["n_blocks"] == 8


def test_console_replay_rejects_unknown_curve():
    console = Console(repo=REPO)
    with pytest.raises(ValueError, match="unknown synthetic curve"):
        console.replay(None, {"name": "random"}, None, 8, 0, env={"kind": "synthetic", "curve": "spiral"})


def test_console_replay_user_surface_with_peak(tmp_path):
    (tmp_path / "spaces").mkdir(exist_ok=True)
    space = {"dimensions": ["a", "b"], "tasks": [{"task": f"t{i}", "at": [i % 3, i // 3]} for i in range(6)]}
    with open(tmp_path / "spaces" / "two.yaml", "w") as f:
        __import__("yaml").safe_dump(space, f)
    console = Console(repo=tmp_path)
    r = console.replay(None, {"name": "gp", "params": {}}, None, 10, 0,
                       env={"kind": "synthetic", "surface": "user", "space": "spaces/two.yaml",
                            "peak": {"task": "t2", "height": 4.0}})
    assert r["space"]["name"] == "two.yaml"
    assert len(r["space"]["tasks"]) == 6
    assert r["space"]["dimensions"] == ["a", "b"]
    # the peak task's drawn values hover around 4 (noise added)
    peak_vals = [b["value"] for b in r["blocks"] if b["task"] == "t2"]
    assert peak_vals and abs(__import__("numpy").mean(peak_vals) - 4.0) < 3.0
    assert r["blocks"][5]["state"]["kind"] == "gp"


def test_console_replay_user_surface_with_values():
    console = Console(repo=REPO)
    # reuse the paper's space file via a user-surface env pointing at it
    r = console.replay(None, {"name": "bandit", "params": {"policy": "ucb1"}}, None, 8, 0,
                       env={"kind": "synthetic", "surface": "user",
                            "space": "spaces/default_1d.yaml",
                            "values": {"high_opac_checker": 2.0, "rest": 0.0, "slow_tap": -1.0,
                                       "fast_tap": 1.0, "low_opac_checker": 0.5}})
    assert r["n_blocks"] == 8
    assert r["blocks"][5]["state"]["kind"] == "bandit"


def test_console_replay_user_surface_rejects_unknown_tasks():
    console = Console(repo=REPO)
    with pytest.raises(ValueError, match="not in the space"):
        console.replay(None, {"name": "random"}, None, 8, 0,
                       env={"kind": "synthetic", "surface": "user", "space": "spaces/default_1d.yaml",
                            "values": {"nope": 1.0}})


# ---------------------------------------------------------------- G9 cache
def test_results_decision_cache_serves_repeated_reads(monkeypatch, tmp_path):
    folder = tmp_path / "results_test"
    (folder / "agent_decision_debug").mkdir(parents=True)
    (folder / "visited_coords_data.pkl").write_bytes(__import__("pickle").dumps([]))
    (folder / "visited_metrics_data.pkl").write_bytes(__import__("pickle").dumps([]))
    (folder / "task_names_data.pkl").write_bytes(__import__("pickle").dumps(["a", "b"]))
    (folder / "block_ids_data.pkl").write_bytes(__import__("pickle").dumps([1, 2]))
    import json as _json
    (folder / "agent_decision_debug" / "agent_decision_block2.json").write_text(
        _json.dumps({"agent_state": {"agent": "gp", "acquisition": "EI", "mu": [0.1, 0.2],
                                     "sigma": [0.3, 0.4], "acq": [0.5, 0.6], "chosen_task_id": "b"},
                     "optimum": {"discrete_task_id": "b"}}))
    console = Console(repo=REPO, results_root=tmp_path)
    import console.server as cs
    calls = []
    orig = cs.normalise_decision
    def counting(b, d):
        calls.append(b)
        return orig(b, d)
    monkeypatch.setattr(cs, "normalise_decision", counting)
    r1 = console.results("results_test")
    r2 = console.results("results_test")
    assert len(calls) == 1          # second read served from the cache
    assert r1["decisions"][2]["next"] == "b"
    assert r2["decisions"][2]["next"] == "b"
    monkeypatch.setattr(cs, "normalise_decision", orig)


# ---------------------------------------------------------------- fit health (degeneracy indicators)
from console.server import decision_health  # noqa: E402


def test_health_ok_for_healthy_fit():
    h = decision_health({"kind": "gp", "length_scale": 0.5, "noise_level": 0.1,
                         "mu": [0.0, 0.5, 1.0], "sigma": [0.4, 0.4, 0.4]},
                        {"len_scale_bounds": [0.1, 1.0]})
    assert h["level"] == "ok" and not h["flags"]


def test_health_flags_length_scale_at_bound():
    h = decision_health({"kind": "gp", "length_scale": 0.1, "noise_level": 0.1,
                         "mu": [0.0, 0.5, 1.0], "sigma": [0.4, 0.4, 0.4]},
                        {"len_scale_bounds": [0.1, 1.0]})
    assert h["level"] == "watch"
    assert any("at its bounds" in f for f in h["flags"])


def test_health_flags_noise_dominance():
    h = decision_health({"kind": "gp", "length_scale": 0.5, "noise_level": 0.95,
                         "mu": [0.0, 0.5, 1.0], "sigma": [0.4, 0.4, 0.4]}, None)
    assert any("noise level" in f for f in h["flags"])


def test_health_degenerate_when_multiple_flags():
    h = decision_health({"kind": "gp", "length_scale": 0.1, "noise_level": 0.999,
                         "mu": [0.0, 0.5, 1.0], "sigma": [0.4, 0.4, 0.4]},
                        {"len_scale_bounds": [0.1, 1.0]})
    assert h["level"] == "degenerate"


def test_health_flags_collapsed_sigma():
    h = decision_health({"kind": "gp", "length_scale": 0.5, "noise_level": 0.1,
                         "mu": [0.1, 0.2, 0.3], "sigma": [0.01, 0.01, 0.01]}, None)
    assert any("collapsed" in f for f in h["flags"])


def test_replay_blocks_carry_health():
    console = Console(repo=REPO)
    r = console.replay(str(RUN.relative_to(REPO)), {"name": "gp", "params": {"acquisition": "ei"}}, None, 12, 0)
    agent_blocks = [b for b in r["blocks"] if b["state"]]
    assert agent_blocks and all("health" in b["state"] for b in agent_blocks)
    # the recorded runs sit in the paper's degenerate regime (noise maximal, ls at bounds)
    levels = {b["state"]["health"]["level"] for b in agent_blocks}
    assert levels & {"watch", "degenerate"}


# ---------------------------------------------------------------- curves on user spaces
def _two_d_space(tmp_path, n=6):
    (tmp_path / "spaces").mkdir(exist_ok=True)
    space = {"dimensions": ["a", "b"],
             "tasks": [{"task": f"t{i}", "at": [i % 3, i // 3]} for i in range(n)]}
    with open(tmp_path / "spaces" / "two.yaml", "w") as f:
        __import__("yaml").safe_dump(space, f)
    return "spaces/two.yaml"


def test_console_replay_curve_on_user_space_peak(tmp_path):
    space = _two_d_space(tmp_path)
    console = Console(repo=tmp_path)
    r = console.replay(None, {"name": "gp", "params": {}}, None, 30, 0,
                       env={"kind": "synthetic", "curve": "peaked", "space": space, "noise_sd": 0.01})
    assert r["space"]["name"] == "two.yaml"
    assert len(r["space"]["tasks"]) == 6
    by = {}
    for b in r["blocks"]:
        by.setdefault(b["task"], []).append(b["value"])
    means = {t: float(np.mean(v)) for t, v in by.items()}
    peak_task = max(means, key=means.get)
    # the default peak sits on the 4th task's x (index 3): t3
    assert peak_task == "t3"
    assert means["t3"] > means[min(means, key=means.get)] + 1.0


def test_console_replay_curve_on_user_space_ramp(tmp_path):
    space = _two_d_space(tmp_path)
    console = Console(repo=tmp_path)
    r = console.replay(None, {"name": "random"}, None, 30, 0,
                       env={"kind": "synthetic", "curve": "ramp", "space": space, "noise_sd": 0.01, "spread": 3.0})
    by = {}
    for b in r["blocks"]:
        by.setdefault(b["task"], []).append(b["value"])
    means = {t: float(np.mean(v)) for t, v in by.items()}
    # ramp along axis 1: x = i % 3 -> t0/t3 (x0) lowest, t2/t5 (x2) highest
    assert means["t2"] > means["t0"] + 1.0
    assert means["t5"] > means["t3"] + 1.0


def test_console_replay_curve_paper_space_unchanged():
    console = Console(repo=REPO)
    r = console.replay(None, {"name": "gp", "params": {"acquisition": "ucb"}}, None, 9, 0,
                       env={"kind": "synthetic", "curve": "peaked"})
    assert r["space"]["name"] == "paper_space.json"
    assert len(r["space"]["tasks"]) == 5
