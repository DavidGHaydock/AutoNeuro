#!/usr/bin/env python3
"""dashboard.py — M1 live dashboard (decision records only; zero loop changes).

Tails the search module's decision-record directory and renders block-rate
panels in a separate process: trajectory, selection values, GP posterior
(recorded), calibration flags, and per-block timing. TR-rate state goes to
state.txt. This process is the ONLY renderer — the loop never imports
matplotlib (docs/dashboard-plan.md).

Usage:
    python scripts/dashboard.py --dir demo_output [--once] [--interval 0.5] [--out dashboard_output]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
# Keep matplotlib's cache inside the workspace (no global writes).
_MPLCONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".mplconfig-dashboard")
os.makedirs(_MPLCONFIG, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPLCONFIG)
import matplotlib.pyplot as plt


def load_records(directory):
    records = []
    for path in sorted(glob.glob(os.path.join(directory, "decision_block*.json"))):
        try:
            with open(path) as f:
                records.append(json.load(f))
        except json.JSONDecodeError:
            continue  # record still being written
    return records


def render(records, out_dir):
    if not records:
        return
    os.makedirs(out_dir, exist_ok=True)
    n = len(records)
    chosen = np.array([r["chosen_point"] for r in records])
    blocks = np.arange(n) + 1
    task_grid = np.array(records[0]["candidate_coords"])
    n_tasks = len(task_grid)

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2))

    # A: trajectory
    ax = axes[0, 0]
    ax.plot(blocks, chosen.reshape(n, -1)[:, 0], "-o", ms=3, color="#3B6FB6")
    ax.set_xticks(np.unique(np.concatenate([task_grid[:, 0], []])))
    ax.set_xlabel("decision index")
    ax.set_ylabel("chosen task coordinate")
    ax.set_title("A. Trajectory")

    # B: selection values heatmap (blocks x tasks)
    ax = axes[0, 1]
    sel = np.array([np.asarray(r["selection_values"], float) for r in records])
    sel = np.where(np.isneginf(sel), np.nan, sel)
    im = ax.imshow(sel.T, aspect="auto", cmap="viridis")
    ax.set_xlabel("decision index")
    ax.set_yticks(range(n_tasks))
    ax.set_yticklabels([f"{c[0]:g}" for c in task_grid], fontsize=7)
    ax.set_title("B. Selection values")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # C: posterior mean + sd at each task (latest record)
    ax = axes[1, 0]
    post_mean = np.asarray(records[-1].get("posterior_mean") or [])
    post_var = np.asarray(records[-1].get("posterior_variance") or [])
    if len(post_mean) == n_tasks:
        ax.errorbar(task_grid[:, 0], post_mean, yerr=np.sqrt(np.clip(post_var, 0, None)),
                    fmt="o-", color="#E08700", ms=4, capsize=2)
        ax.set_xlabel("task coordinate")
        ax.set_ylabel("posterior mean ± sd")
        ax.set_title(f"C. Surrogate posterior (decision {n})")
    else:
        ax.text(0.5, 0.5, "no posterior in records", ha="center", va="center")
        ax.set_title("C. Surrogate posterior")

    # D: timing + calibration flags
    ax = axes[1, 1]
    t = np.array([r["wall_clock"] for r in records])
    dt = np.diff(t) * 1000
    if len(dt):
        ax.bar(blocks[1:], dt, color="#2E8B57")
        ax.axhline(1000, color="#C44E52", ls="--", lw=1, label="TR budget (1 s)")
        ax.set_xlabel("decision index")
        ax.set_ylabel("inter-decision time (ms)")
    flags = [(r["n_observations"],
              (r.get("calibration") or {}).get("miscalibration_flag"),
              (r.get("calibration") or {}).get("degeneracy_flag")) for r in records]
    ax2 = ax.twinx()
    ax2.set_yticks([])
    for bi, (nobs, mcal, degen) in enumerate(flags, 1):
        marks = []
        if mcal:
            marks.append("CAL")
        if degen:
            marks.append("DEG")
        if marks:
            ax2.text(bi, 0.5, "+".join(marks), ha="center", fontsize=6, color="#C44E52",
                     rotation=90, va="center")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("D. Timing + calibration flags")

    fig.suptitle("AutoNeuro live dashboard — decision records (M1; loop untouched)",
                 fontsize=10, y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "dashboard.png"), dpi=150)
    plt.close(fig)

    last = records[-1]
    state = (f"decisions={n} last_task={last['chosen_task_id']} "
             f"n_obs={last['n_observations']} policy={last['selection_policy']} "
             f"calibration={'ok' if not (last.get('calibration') or {}).get('miscalibration_flag') else 'FLAG'}")
    with open(os.path.join(out_dir, "state.txt"), "w") as f:
        f.write(state + "\n")
    print(f"[dashboard] {state}")


def main():
    ap = argparse.ArgumentParser(description="AutoNeuro live dashboard (M1)")
    ap.add_argument("--dir", default="demo_output", help="decision-record directory")
    ap.add_argument("--out", default="dashboard_output", help="output directory")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--once", action="store_true", help="render once and exit")
    args = ap.parse_args()

    if args.once:
        render(load_records(args.dir), args.out)
        return
    last_n = -1
    try:
        while True:
            records = load_records(args.dir)
            if len(records) != last_n:
                render(records, args.out)
                last_n = len(records)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[dashboard] stopped")


if __name__ == "__main__":
    main()
