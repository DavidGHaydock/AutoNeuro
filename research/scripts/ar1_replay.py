"""R2.2: refit every recorded run's block metric (paper's standardised regressor, dummies dropped) with OLS and
with AR(1) prewhitening, from the saved region means. Reports rho, |z| and whether the task ordering changes."""
import sys, csv
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]; sys.path.insert(0, str(D / "research" / "scripts"))
import regressor_replay as R
from processing.metrics import make_metric, glm_fit
from scipy.stats import spearmanr
library = R.TaskLibrary(R.REPO / "tasks"); space = R.DiscreteSpace.from_summary(R.PAPER_SPACE)
folders = sorted(p for p in (R.REPO / "research" / "recorded_runs").glob("*/results_*") if p.is_dir())
rows = []
for f in folders:
    data, bids, names, motion, recorded = R.load(f)
    keep = bids != -1
    Y = np.array([np.zeros(2) if v is None else np.asarray(v, float).reshape(-1)[:2] for v in data])
    X, blocks = R.design(bids, names, motion, library, True)
    bids = np.where(np.isin(bids, blocks) | (bids <= 0), bids, 0)
    z = {}
    for pw in ("none", "ar1"):
        z[pw] = np.asarray(make_metric("two_regions_glm_diff", prewhiten=pw).compute(Y[keep], X[keep], len(blocks), None, block_ids=bids[keep]), float).reshape(-1)
    rho = [glm_fit(X[keep], Y[keep][:, j], "ar1")["rho"] for j in (0, 1)]
    tasks = [names[np.where(bids == b)[0][0]] for b in blocks]
    def task_means(v):
        by = {}
        for t, x in zip(tasks, v): by.setdefault(t, []).append(x)
        return {t: float(np.mean(x)) for t, x in by.items()}
    m0, m1 = task_means(z["none"]), task_means(z["ar1"])
    order0 = sorted(m0, key=m0.get); order1 = sorted(m1, key=m1.get)
    rows.append(dict(run=f.name, blocks=len(blocks), rho_a=rho[0], rho_b=rho[1],
                     mean_abs_z_ols=float(np.mean(np.abs(z["none"]))), mean_abs_z_ar1=float(np.mean(np.abs(z["ar1"]))),
                     ratio_ar1_over_ols=float(np.mean(np.abs(z["ar1"])) / np.mean(np.abs(z["none"]))),
                     spearman_blocks=float(spearmanr(z["none"], z["ar1"]).correlation),
                     max_abs_block_diff=float(np.max(np.abs(z["ar1"] - z["none"]))),
                     same_best_task=order0[-1] == order1[-1], same_task_order=order0 == order1,
                     best_ols=order0[-1], best_ar1=order1[-1]))
out = D / "research" / "benchmarks" / "2026-11-06" / "ar1_replay.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import pandas as pd
df = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
feb = df[df.run.str.contains("202602")]
print("\nFeb runs (n=%d): rho a mean %.2f [%.2f, %.2f], rho b mean %.2f [%.2f, %.2f]" % (len(feb), feb.rho_a.mean(), feb.rho_a.min(), feb.rho_a.max(), feb.rho_b.mean(), feb.rho_b.min(), feb.rho_b.max()))
print("ratio |z| ar1/ols: mean %.3f, range %.3f to %.3f" % (feb.ratio_ar1_over_ols.mean(), feb.ratio_ar1_over_ols.min(), feb.ratio_ar1_over_ols.max()))
print("spearman between block z vectors: min %.3f; same best task %d/%d; same full order %d/%d" % (feb.spearman_blocks.min(), feb.same_best_task.sum(), len(feb), feb.same_task_order.sum(), len(feb)))
print("wrote", out)
