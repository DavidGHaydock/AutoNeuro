# truth abuv owt
"""Animated replay of one recorded run through one design, for the console Monitor.

Runs the paper's replay (research/benchmark.py) block by block at a throttle
(default 0.7 s/block) and writes each block's state into a results folder in the
exact format the console Monitor page reads (visited_coords / visited_metrics /
task_names / block_ids pickles + agent_decision_debug JSONs). Point the console's
Monitor page at the emitted folder with refresh on 'live' and watch the choices,
the metric history and the surrogate posterior update block by block.

Usage (from the repo root):
    python research/scripts/replay_live.py --run 2026-02-09 --agent gp_ei
Options: --blocks N (default: the recorded run's length), --pace S (seconds per
block, default 0.7), --seed N, --out DIR (default results/).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "autoNeuro"))
sys.path.insert(0, str(REPO))  # so `research.benchmark` resolves (namespace package)

from research.benchmark import (AGENTS_COMPARED, PAPER_BURN_IN, PAPER_SPACE, Replay,  # noqa: E402
                                RecordedRun, build_agent, list_recorded_runs)
from core.experiment import DiscreteSpace  # noqa: E402

HERE = Path(__file__).resolve().parent
RECORDED = HERE.parent / "recorded_runs"


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    return o


def _atomic_pickle(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def find_run(name: str) -> Path:
    """Match a recorded run folder by substring (date, folder name, or index)."""
    runs = sorted(list_recorded_runs(RECORDED))
    if not runs:
        raise SystemExit(f"no recorded runs under {RECORDED}")
    if name.isdigit():
        return runs[int(name) % len(runs)]
    hits = [p for p in runs if name in str(p)]
    if not hits:
        raise SystemExit(f"no recorded run matches {name!r}; have: "
                         + ", ".join(str(p.relative_to(RECORDED)) for p in runs))
    if len(hits) > 1:
        print(f"note: {name!r} matches several runs; using {hits[0].relative_to(RECORDED)}")
    return hits[0]


def replay_to_monitor(run_dir: Path, agent_key: str, blocks: int | None, pace: float,
                      seed: int, out_root: Path) -> Path:
    """Replay `run_dir` through `agent_key`, writing a monitor-format folder; returns its path."""
    run = RecordedRun(run_dir)
    source = Replay(run)
    space = DiscreteSpace.from_summary(PAPER_SPACE)
    agent_name, params = AGENTS_COMPARED[agent_key]
    agent = build_agent(agent_name, **params)
    agent.reset(space, rng=np.random.default_rng(seed + 1_000_003))
    rng = np.random.default_rng(seed)
    n_blocks = int(blocks or run.n_blocks_with_metric)
    n_blocks = min(n_blocks, run.n_blocks_with_metric)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = out_root / f"results_replay_{stamp}_{agent_key}"
    (folder / "agent_decision_debug").mkdir(parents=True, exist_ok=True)

    coords, metrics, tasks, block_ids, log_lines = [], [], [], [], []
    obs_idx = []  # space index of every observation, in order — what the agents' update() expects
    for b in range(n_blocks):
        t0 = time.perf_counter()
        if b < len(PAPER_BURN_IN):
            task = space.index_of(PAPER_BURN_IN[b])
            decision = None
        else:
            agent.update(obs_idx, metrics, noise=[source.noise_sd] * len(metrics))
            task = int(agent.propose())
            decision = {"agent_state": _jsonable(agent.state()),
                        "optimum": {"discrete_task_id": space.task_ids[task]}}
        dt = time.perf_counter() - t0
        value = float(source.draw(task, rng))
        obs_idx.append(task)
        coords.append(space.coordinates[task].tolist())
        metrics.append(value)
        tasks.append(space.task_ids[task])
        block_ids.append(b + 1)
        log_lines.append({"block": b + 1, "task": space.task_ids[task], "value": value,
                          "decision_ms": round(dt * 1000, 4),
                          "kind": "burn-in" if decision is None else "agent"})

        # write the folder the Monitor reads, block by block
        _atomic_pickle(coords, folder / "visited_coords_data.pkl")
        _atomic_pickle(metrics, folder / "visited_metrics_data.pkl")
        _atomic_pickle(tasks, folder / "task_names_data.pkl")
        _atomic_pickle(block_ids, folder / "block_ids_data.pkl")
        if decision is not None:
            with open(folder / "agent_decision_debug" / f"agent_decision_block{b + 1}.json", "w") as f:
                json.dump(decision, f, indent=2)
        with open(folder / "replay_log.jsonl", "a") as f:
            f.write(json.dumps(log_lines[-1]) + "\n")
        print(f"[replay] block {b + 1}/{n_blocks}: {space.task_ids[task]} "
              f"value={value:+.3f} decision={dt * 1000:.2f} ms")
        if pace > 0 and b + 1 < n_blocks:
            time.sleep(pace)
    print(f"replay complete: {folder} (select this folder on the console's Monitor page, refresh 'live')")
    return folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=None, help="recorded run folder or substring, e.g. 2026-02-09 (default: first)")
    ap.add_argument("--agent", default="gp_ei", choices=sorted(AGENTS_COMPARED))
    ap.add_argument("--blocks", type=int, default=None, help="blocks to replay (default: the recorded run's length)")
    ap.add_argument("--pace", type=float, default=0.7, help="seconds between blocks (0 = as fast as possible)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "results"), help="results root (the console lists results_* folders here)")
    args = ap.parse_args(argv)

    run_dir = find_run(args.run) if args.run else sorted(list_recorded_runs(RECORDED))[0]
    replay_to_monitor(run_dir, args.agent, args.blocks, args.pace, args.seed, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
