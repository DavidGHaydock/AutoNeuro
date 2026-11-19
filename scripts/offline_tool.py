# truth abuv owt
"""Console face of the paper's offline tool (Simulated Demonstration section).

    python scripts/offline_tool.py replay <results_dir> [--strategies fixed,random,balanced,bandit_ucb1,bandit_thompson,gp_ucb,gp_ei]
    python scripts/offline_tool.py ablate [--blocks 30] [--out data/ablation]

`replay` re-drives the recorded run's per-task values through the policy
battery with the paper's history-in-hand regret, prints the paper-style
summary and writes dashboard records; `ablate` runs the one-change-at-a-time
battery on the canonical synthetic surface. Both end by printing the
dashboard command (--runs mode for the battery).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from autoNeuro.core.task_space import DiscreteTaskSpace
from autoNeuro.offline import load_recorded_run, replay_battery, ablate

TASKS = ["fast_tap", "slow_tap", "rest", "low_opac_checker", "high_opac_checker"]


def _ts():
    return DiscreteTaskSpace(points=np.array([-1.0, -0.5, 0.0, 0.5, 1.0]), task_ids=TASKS)


def cmd_replay(args):
    if load_recorded_run(args.dir) is None:
        print(f"no visited_coords/visited_metrics pickles in {args.dir}; "
              f"nothing to replay")
        return 1
    strategies = args.strategies.split(",")
    records, summary = replay_battery(args.dir, _ts(), strategies=strategies,
                                      seeds=(0, 1, 2), record_dir=args.out)
    print(f"replayed the recorded run with {len(records)} runs across "
          f"{len(strategies)} policies (history-in-hand regret):")
    for name, s in summary.items():
        print(f"  {name:16s} regret {s['final_cumulative_regret']:>14s}   "
              f"on-best {s['on_best_fraction']:>5s}   rank {s['mean_rank']}")
    print("\nOpen the GUI with the run selector:")
    print(f"  python -m autoneuro_dashboard --replay {args.out} --runs")
    return 0


def cmd_ablate(args):
    ts = _ts()
    replay_values = None
    if args.replay:
        loaded = load_recorded_run(args.replay)
        if loaded is None:
            print(f"no recorded pickles in {args.replay}")
            return 1
        pts = np.asarray(ts.points, float).ravel()
        per_task = {}
        for c, m in zip(loaded["coords"], loaded["metrics"]):
            i = int(np.argmin(np.abs(pts - c)))
            per_task.setdefault(i, []).append(m)
        replay_values = np.array([np.mean(per_task[i]) if i in per_task else 0.0
                                  for i in range(len(pts))])
    rows = ablate(ts, surface=None, replay_values=replay_values,
                  strategies=("gp_ucb",), n_blocks=args.blocks, record_dir=args.out)
    print("one change at a time (post-burn-in exploitation fraction):")
    for r in rows:
        print(f"  {r['change']:18s} {r['exploitation']:.2f}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="AutoNeuro offline tool (the paper's simulation section)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("replay")
    p.add_argument("dir", help="recorded results directory (visited_coords/visited_metrics pickles)")
    p.add_argument("--strategies", default="fixed,random,balanced,bandit_ucb1,bandit_thompson,gp_ucb,gp_ei")
    p.add_argument("--out", default="data/offline-replay")
    p.set_defaults(fn=cmd_replay)
    a = sub.add_parser("ablate")
    a.add_argument("--blocks", type=int, default=30)
    a.add_argument("--replay", default=None, help="recorded results dir (optional)")
    a.add_argument("--out", default="data/ablation")
    a.set_defaults(fn=cmd_ablate)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
