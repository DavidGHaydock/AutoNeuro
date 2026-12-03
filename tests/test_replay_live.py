# truth abuv owt
"""Tests for the animated replay bridge and the console's results-root handling."""
import importlib.util
import json
import pickle
from pathlib import Path

import pytest

from console.server import Console

REPO = Path(__file__).resolve().parents[1]


def _load_replay_live():
    spec = importlib.util.spec_from_file_location("replay_live", REPO / "research" / "scripts" / "replay_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _first_run():
    rl = _load_replay_live()
    runs = sorted(rl.list_recorded_runs(rl.RECORDED))
    return runs[0]


def test_replay_emits_monitor_format(tmp_path):
    rl = _load_replay_live()
    folder = rl.replay_to_monitor(_first_run(), "gp_ei", blocks=9, pace=0.0, seed=0, out_root=tmp_path)
    assert folder.name.startswith("results_replay_")
    coords = pickle.load(open(folder / "visited_coords_data.pkl", "rb"))
    metrics = pickle.load(open(folder / "visited_metrics_data.pkl", "rb"))
    tasks = pickle.load(open(folder / "task_names_data.pkl", "rb"))
    block_ids = pickle.load(open(folder / "block_ids_data.pkl", "rb"))
    assert len(coords) == len(metrics) == len(tasks) == len(block_ids) == 9
    assert block_ids == list(range(1, 10))
    # 5 burn-in blocks, then one decision JSON per agent-driven block
    decisions = sorted((folder / "agent_decision_debug").glob("agent_decision_block*.json"))
    assert [d.name for d in decisions] == [f"agent_decision_block{b}.json" for b in (6, 7, 8, 9)]
    lines = (folder / "replay_log.jsonl").read_text().splitlines()
    assert len(lines) == 9
    assert json.loads(lines[0])["kind"] == "burn-in"
    assert json.loads(lines[5])["kind"] == "agent"


def test_replay_folder_reads_through_console_reader(tmp_path):
    rl = _load_replay_live()
    folder = rl.replay_to_monitor(_first_run(), "gp_ei", blocks=9, pace=0.0, seed=0, out_root=tmp_path)
    console = Console(results_root=tmp_path)
    names = console.results_folders()
    assert folder.name in names
    r = console.results(folder.name)
    assert len(r["sequence"]) == 9
    assert r["latest"]["kind"] == "gp"
    assert r["latest"]["next"] == "low_opac_checker"  # first agent choice on this run+seed
    assert r["latest"]["acquisition"] == "EI"


def test_console_lists_nested_recorded_run_folders(tmp_path):
    nested = tmp_path / "2026-02-09" / "results_20260209_173832"
    nested.mkdir(parents=True)
    (nested / "visited_metrics_data.pkl").write_bytes(pickle.dumps([]))
    console = Console(results_root=tmp_path)
    assert console.results_folders() == ["2026-02-09/results_20260209_173832"]
    assert console.results("2026-02-09/results_20260209_173832")["sequence"] == []


def test_replay_respects_burn_in_then_agent(tmp_path):
    rl = _load_replay_live()
    folder = rl.replay_to_monitor(_first_run(), "random", blocks=7, pace=0.0, seed=1, out_root=tmp_path)
    tasks = pickle.load(open(folder / "task_names_data.pkl", "rb"))
    assert tasks[:5] == ["high_opac_checker", "rest", "slow_tap", "fast_tap", "low_opac_checker"]
    assert len(tasks) == 7
