"""R2.2 decision replay: refit each February run block by block (volumes up to the end of block B) with OLS and
with AR(1) prewhitening, hand the per-block z values to the paper's GP-UCB agent, and compare its choice of the
next task with (a) the recorded choice and (b) the OLS refit's choice."""
import sys, csv
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]; sys.path.insert(0, str(D / "research" / "scripts")); sys.path.insert(0, str(D / "research"))
import regressor_replay as R
import benchmark as O
from processing.metrics import make_metric
from agent.agent import gp_ucb_decision, PAPER_GP_SETTINGS
library = R.TaskLibrary(R.REPO / "tasks")
rows = []
for f in sorted(p for p in (R.REPO / "research" / "recorded_runs").glob("2026-02*/results_*") if p.is_dir()):
    run = O.RecordedRun(f)
    data, bids, names, motion, recorded = R.load(f)
    Y = np.array([np.zeros(2) if v is None else np.asarray(v, float).reshape(-1)[:2] for v in data])
    n_dec = agree_rec_ols = agree_rec_ar1 = agree_ols_ar1 = 0
    for B, rec in sorted(run.decisions.items()):
        idx_B = np.where(bids == B)[0]
        if len(idx_B) == 0: continue
        end = idx_B[-1] + 1
        b_, n_, m_ = bids[:end], names[:end], motion[:end]
        X, blocks = R.design(b_, n_, m_, library, True)
        if len(blocks) != B: continue            # a dropped short block: skip this decision
        keep = b_ != -1
        bb = np.where(np.isin(b_, blocks) | (b_ <= 0), b_, 0)
        choice = {}
        for pw in ("none", "ar1"):
            z = np.asarray(make_metric("two_regions_glm_diff", prewhiten=pw).compute(Y[:end][keep], X[keep], B, None, block_ids=bb[keep]), float).reshape(-1)
            idx, _ = gp_ucb_decision(run.visited_coords[:B], run.metric_sign * z, run.space.coordinates, **PAPER_GP_SETTINGS)
            choice[pw] = run.space.task_ids[idx]
        recorded_choice = rec["optimum"]["discrete_task_id"]
        n_dec += 1
        agree_rec_ols += choice["none"] == recorded_choice
        agree_rec_ar1 += choice["ar1"] == recorded_choice
        agree_ols_ar1 += choice["none"] == choice["ar1"]
    rows.append(dict(run=f.name, decisions=n_dec, ols_refit_matches_recorded=agree_rec_ols, ar1_matches_recorded=agree_rec_ar1, ar1_matches_ols_refit=agree_ols_ar1))
    print(rows[-1], flush=True)
out = D / "research" / "benchmarks" / "2026-11-06" / "ar1_decisions.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
tot = {k: sum(r[k] for r in rows) for k in rows[0] if k != "run"}
print("TOTAL", tot)
print("wrote", out)
