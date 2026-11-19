from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "autoNeuro"))

from core.experiment import TaskLibrary, DiscreteSpace          # noqa: E402
from processing.processing import block_regressor                # noqa: E402
from processing.metrics import make_metric                       # noqa: E402

PAPER_SPACE = REPO / "research" / "recorded_runs" / "paper_space.json"
TR = 1.0
POLY = 2


def load(folder: Path):
    pk = lambda n: pickle.load(open(folder / f"{n}_data.pkl", "rb"))
    data = pk("m1_v1"); bids = np.asarray(pk("block_ids")); names = list(pk("task_names"))
    motion = pk("motion_parameters")
    recorded = np.asarray(pk("visited_metrics"), float).reshape(-1)
    return data, bids, names, motion, recorded


def design(bids, names, motion, library, standardize):
    """The run-level design exactly as core/main.py builds it."""
    n = len(bids); blocks = sorted(set(int(b) for b in bids if b > 0))
    lens = {b: int((bids == b).sum()) for b in blocks}
    if len(blocks) > 1 and lens[blocks[-1]] < 0.6 * np.median([lens[b] for b in blocks[:-1]]):
        bids = np.where(bids == blocks[-1], 0, bids); blocks = blocks[:-1]
    X_task = np.zeros((n, len(blocks)))
    for j, b in enumerate(blocks):
        idx = np.where(bids == b)[0]
        task = names[idx[0]]
        m = library.variants[task][0]
        hrf = block_regressor(m.timeline(), TR, standardize=standardize)
        X_task[idx[:len(hrf)], j] = hrf[:len(idx)]
    t = np.linspace(-1, 1, n); P = np.polynomial.legendre.legvander(t, POLY)[:, 1:]
    const = np.ones((n, 1))
    mp = np.vstack([np.asarray(m).reshape(-1)[:6] for m in motion]); mp = np.vstack([np.zeros((1, 6)), mp[:-1]])
    return np.column_stack([X_task, const, P, mp]), blocks


def refit(folder: Path, library: TaskLibrary, space: DiscreteSpace, standardize: bool):
    data, bids, names, motion, recorded = load(folder)
    keep = bids != -1
    Y = np.array([np.zeros(2) if v is None else np.asarray(v, float).reshape(-1)[:2] for v in data])
    X, blocks = design(bids, names, motion, library, standardize)
    bids = np.where(np.isin(bids, blocks) | (bids <= 0), bids, 0)
    z = make_metric("two_regions_glm_diff").compute(Y[keep], X[keep], len(blocks), None, block_ids=bids[keep])
    z = np.asarray(z, float).reshape(-1)
    tasks = [names[np.where(bids == b)[0][0]] for b in blocks]
    k = min(len(z), len(recorded))
    sign = 1 if np.mean(np.abs(z[:k] - recorded[:k])) <= np.mean(np.abs(-z[:k] - recorded[:k])) else -1
    err = float(np.max(np.abs(sign * z[:k] - recorded[:k]))) if k else float("nan")
    zz = sign * z
    by = {}
    for t, v in zip(tasks, zz):
        by.setdefault(t, []).append(v)
    groups = [np.asarray(v) for v in by.values() if len(v)]
    grand = zz.mean(); kg = len(groups)
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups); ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    F = (ssb / max(kg - 1, 1)) / (ssw / max(len(zz) - kg, 1)) if ssw > 0 and len(zz) > kg else float("nan")
    xs = np.array([space.coordinates[space.index_of(t)][0] for t in tasks])
    from scipy.stats import spearmanr
    rho = float(spearmanr(xs, zz).correlation) if len(set(xs)) > 1 else float("nan")
    return {"blocks": len(blocks), "sign": sign, "reconstruction_max_err": err, "F": float(F), "rho_coord": rho,
            "means": {t: float(np.mean(v)) for t, v in by.items()}, "n": {t: len(v) for t, v in by.items()}}


def main(argv):
    library = TaskLibrary(REPO / "tasks")
    space = DiscreteSpace.from_summary(PAPER_SPACE)
    folders = [Path(a) for a in argv] or sorted(p for p in (REPO / "research" / "recorded_runs").glob("*/results_*") if p.is_dir())
    rows = []
    order = ["fast_tap", "slow_tap", "rest", "low_opac_checker", "high_opac_checker"]
    print(f"{'run':28s} {'regressor':12s} {'blk':>3s} {'recon':>7s} {'F':>6s} {'rho':>6s}  " + " ".join(f"{t[:9]:>9s}" for t in order))
    for f in folders:
        for standardize, label in ((True, "standardised"), (False, "level")):
            try:
                r = refit(f, library, space, standardize)
            except Exception as e:
                print(f"{f.name:28s} {label:12s} failed: {e}"); continue
            means = " ".join(f"{r['means'].get(t, float('nan')):+9.2f}" for t in order)
            print(f"{f.name:28s} {label:12s} {r['blocks']:3d} {r['reconstruction_max_err']:7.3f} {r['F']:6.1f} {r['rho_coord']:+6.2f}  {means}")
            rows.append({"run": f.name, "regressor": label, **{k: r[k] for k in ("blocks", "sign", "reconstruction_max_err", "F", "rho_coord")},
                         **{f"mean_{t}": r["means"].get(t) for t in order}, **{f"n_{t}": r["n"].get(t, 0) for t in order}})
    out = REPO / "research" / "benchmarks" / "regressor_replay.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main(sys.argv[1:])
