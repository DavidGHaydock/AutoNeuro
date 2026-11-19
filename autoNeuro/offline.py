# truth abuv owt
"""offline.py — the paper's offline tool, toolbox-side.

The simulated-demonstration section promises: recorded-run replay, the
seven-policy battery with history-in-hand regret, ranks and decision times,
the one-change-at-a-time ablation, and the AR(1) re-analysis. This module is
the console face of that machinery, over the BenchmarkEngine and the metric
suite.
"""
import glob
import json
import os
import pickle

import numpy as np

from .benchmark import BenchmarkEngine

PAPER_BATTERY = ["fixed", "random", "balanced", "bandit_ucb1", "bandit_thompson",
                 "gp_ucb", "gp_ei"]

# per-label strategy specs for the battery (gp_ei = the GP with the EI policy)
BATTERY_SPECS = {"gp_ei": ("gp_ucb", {"selection_policy": "ei"})}


def load_recorded_run(results_dir):
    """Load one recorded run's block history from the scanner results folder
    (visited_coords_data.pkl / visited_metrics_data.pkl, the recovery format).

    Returns {"coords": (n,), "metrics": (n,), "task_ids": [...]} or None when
    the folder has no such pickles."""
    results_dir = os.path.abspath(results_dir)
    out = {}
    for name, key in [("visited_coords_data.pkl", "coords"),
                      ("visited_metrics_data.pkl", "metrics")]:
        path = os.path.join(results_dir, name)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            out[key] = np.asarray(pickle.load(f), float).ravel()
    return out


def replay_battery(results_dir, task_space, strategies=None, burn_in=5,
                   seeds=(0, 1, 2), record_dir=None):
    """The paper's replay benchmark: the policy battery re-driven over a
    recorded run's per-task values, with the paper's history-in-hand regret.

    returns (records, summary) where summary aggregates mean +- sd across
    seeds for final cumulative regret, on-best fraction and mean rank."""
    loaded = load_recorded_run(results_dir)
    if loaded is None:
        raise ValueError(f"{results_dir} has no visited_coords/visited_metrics pickles")
    pts = np.asarray(task_space.points, float).ravel()
    per_task = {}
    for c, m in zip(loaded["coords"], loaded["metrics"]):
        i = int(np.argmin(np.abs(pts - c)))
        per_task.setdefault(i, []).append(m)
    values = np.array([np.mean(per_task[i]) if i in per_task else 0.0
                       for i in range(len(pts))])
    strategies = list(strategies or PAPER_BATTERY)
    engine = BenchmarkEngine(task_space, replay_values=values, burn_in=burn_in,
                             strategy_names=strategies, seeds=seeds,
                             record_dir=record_dir, regret_mode="empirical",
                             strategy_specs=BATTERY_SPECS)
    records = engine.run(n_blocks=len(loaded["coords"]))
    summary = {}
    for name in strategies:
        rows = [r for r in records if r["strategy"] == name]
        summary[name] = {
            "final_cumulative_regret": f"{np.mean([r['final_cumulative_regret'] for r in rows]):.2f} "
                                       f"+/- {np.std([r['final_cumulative_regret'] for r in rows]):.2f}",
            "on_best_fraction": f"{np.mean([r['on_best_fraction'] for r in rows]):.2f}",
            "mean_rank": (f"{np.mean([r['mean_rank'] for r in rows]):.2f}"
                          if rows[0]["mean_rank"] is not None else None),
        }
    return records, summary


def ablate(task_space, surface=None, replay_values=None, burn_in=5,
           strategies=("gp_ucb",), n_blocks=30, record_dir=None):
    """The paper's one-change-at-a-time battery (Figure 6c). Each alternative
    setting is run with everything else held at the as-run configuration; the
    score is the post-burn-in exploitation fraction (mean over seeds)."""
    base = dict(kappa0=50.0, schedule="log", len_bounds=(0.1, 1.0), nu=2.0,
                len_scale_init=1.0, burn_in=burn_in)
    changes = {
        "as_run": {},
        "kappa0=20": {"kappa0": 20.0},
        "kappa0=100": {"kappa0": 100.0},
        "kappa_static": {"schedule": "static"},
        "len_bounds_wide": {"len_bounds": (0.05, 3.0)},
        "nu=1.5": {"nu": 1.5},
        "burn_in=3": {"burn_in": 3},
        "burn_in=8": {"burn_in": 8},
    }
    rows = []
    for label, change in changes.items():
        kwargs = {"kappa0": base["kappa0"], "kappa_schedule": base["schedule"],
                  "len_bounds": base["len_bounds"], "nu": base["nu"]}
        if "schedule" in change:
            change = dict(change)
            change["kappa_schedule"] = change.pop("schedule")
        kwargs.update({k: v for k, v in change.items() if k in kwargs})
        bi = change.get("burn_in", base["burn_in"])
        engine = BenchmarkEngine(task_space, surface=surface, replay_values=replay_values,
                                 burn_in=bi, strategy_names=list(strategies), seeds=(0, 1),
                                 strategy_kwargs=kwargs,
                                 record_dir=(os.path.join(record_dir, label)
                                             if record_dir else None),
                                 regret_mode="oracle")
        recs = engine.run(n_blocks=n_blocks)
        rows.append({"change": label,
                     "exploitation": float(np.mean([r["on_best_fraction"] for r in recs]))})
    return rows


def ar1_reanalysis(data, design_matrix, region_order="cminusf"):
    """The paper's AR(1) re-analysis on one run's (data, design): the mean
    attenuation ratio |z_prewhitened| / |z_ols|, and whether the best-ranked
    task changed."""
    from .processing.metrics import get_metric
    z_ols, _, _ = get_metric("two_regions_glm_diff", region_order=region_order).compute(
        data, design_matrix)
    z_pw, _, aux = get_metric("two_regions_glm_prewhitened", region_order=region_order).compute(
        data, design_matrix)
    ratio = float(np.mean(np.abs(z_pw)) / max(np.mean(np.abs(z_ols)), 1e-12))
    changed = bool(np.argmax(z_ols) != np.argmax(z_pw))
    return {"attenuation_ratio": ratio, "best_task_changed": changed,
            "rho_a": aux["rho_a"], "rho_b": aux["rho_b"]}
