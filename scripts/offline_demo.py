# truth abuv owt
"""Offline demo: the whole loop without a scanner.

Generates a synthetic 4-D run (two-blob phantom with injected rigid motion and
per-block activation), runs it through the preprocessing module slot
(realign -> mask -> nuisance), computes the two-region GLM metric per block,
then benchmarks the search strategies and writes dashboard-readable decision
records. Prints the one command that opens the offline GUI on the results.

Usage:
    python scripts/offline_demo.py [--blocks 30] [--strategies gp_ucb,portfolio,random] [--out data/offline-demo]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from autoNeuro.benchmark import BenchmarkEngine
from autoNeuro.core.task_space import DiscreteTaskSpace
from autoNeuro.processing import get_preprocessor
from autoNeuro.processing.metrics import get_metric

ROI_A = "high_opac_checker"     # the metric's maximised region


TASK_GAIN = {"fast_tap": -1.0, "slow_tap": -0.5, "rest": 0.0,
             "low_opac_checker": 0.5, "high_opac_checker": 1.0}


def make_run(block_ids, shape=(20, 20, 16), seed=0):
    """A 4-D synthetic run: static anatomy plus per-volume rigid motion and a
    task-modulated signal in two ROIs (checkerboard tasks drive ROI A up and
    ROI B down; tapping tasks the reverse)."""
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    anat = np.exp(-(((x - 10) / 3) ** 2 + ((y - 10) / 3.5) ** 2 + ((z - 8) / 3) ** 2)) + \
        0.8 * np.exp(-(((x - 13) / 2) ** 2 + ((y - 5) / 2.5) ** 2 + ((z - 12) / 2) ** 2))
    roi_a = np.exp(-(((x - 6) / 1.8) ** 2 + ((y - 12) / 1.8) ** 2 + ((z - 6) / 1.8) ** 2))
    roi_b = np.exp(-(((x - 14) / 1.8) ** 2 + ((y - 6) / 1.8) ** 2 + ((z - 12) / 1.8) ** 2))
    wm = np.exp(-(((x - 10) / 2.2) ** 2 + ((y - 9) / 2.2) ** 2 + ((z - 7) / 2.2) ** 2))
    from scipy import ndimage
    n = len(block_ids)
    hrf = np.linspace(-0.5, 2.7, 14)
    gain_t = np.array([TASK_GAIN.get(b, 0.0) if isinstance(b, str) else 0.0
                       for b in block_ids])
    act = np.convolve(gain_t, hrf)[:n]        # HRF-shaped task activation
    vols = []
    for t in range(n):
        motion = rng.uniform(-0.8, 0.8, 3)
        vol = ndimage.shift(anat, motion, order=1)
        vol += 1.5 * act[t] * roi_a - 1.5 * act[t] * roi_b
        vol += rng.normal(0, 0.03, shape)     # thermal noise
        vols.append(vol)
    return np.stack(vols, -1), {"roi_a": roi_a > 0.5, "roi_b": roi_b > 0.5,
                                "wm": wm > 0.5, "csf": np.zeros(shape, bool)}


def region_series(vols, mask):
    m = np.asarray(mask, bool)
    return np.array([v[m].mean() for v in vols])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=30)
    parser.add_argument("--strategies", default="gp_ucb,portfolio,random")
    parser.add_argument("--out", default="data/offline-demo")
    args = parser.parse_args(argv)

    grid = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    ts = DiscreteTaskSpace(points=grid, task_ids=["fast_tap", "slow_tap", "rest",
                                                  "low_opac_checker", "high_opac_checker"])
    n_vols = 60
    block_ids = ([ts.task_ids[0]] * 4 + list(ts.task_ids) * 12 + [ts.task_ids[2]])[:n_vols]
    vols, masks = make_run(block_ids)
    print(f"synthetic run: {vols.shape[3]} volumes, {vols.shape[:3]} voxels")

    # 1) preprocessing module slot: realign -> mask -> nuisance
    pre = get_preprocessor("pipeline", steps=[
        get_preprocessor("rigid_realign", downsample=4, refine=False),
        get_preprocessor("smoothing", fwhm_voxels=1.5),
        get_preprocessor("nuisance_regressors", nuisance_masks={"wm": masks["wm"],
                                                                "csf": masks["csf"]}),
    ])
    cleaned = []
    motions = []
    for t in range(n_vols):
        v, meta = pre.preprocess(vols[..., t])
        cleaned.append(v)
        motions.append(meta.get("motion"))
        if (t + 1) % 10 == 0:
            print(f"  realigned {t + 1}/{n_vols} volumes...", flush=True)
    print(f"preprocessing: {n_vols} volumes realigned; "
          f"mean |motion| = {np.abs([m['tx'] for m in motions if 'tx' in m]).mean():.2f} vox, "
          f"final RMS = {motions[-1]['rms']:.3f}")
    cleaned = np.stack(cleaned, -1)
    # per-volume QC telemetry (FD from the realign params, DVARS from volume diffs)
    telemetry_path = os.path.join(args.out, "telemetry.jsonl")
    os.makedirs(args.out, exist_ok=True)
    with open(telemetry_path, "w") as f:
        import json as _json
        prev = None
        for t in range(n_vols):
            m = motions[t] or {}
            if t > 0 and "tx" in m and "tx" in (motions[t - 1] or {}):
                p = motions[t - 1]
                fd = abs(m["tx"] - p["tx"]) + abs(m["ty"] - p["ty"]) + abs(m["tz"] - p["tz"])
            else:
                fd = 0.0
            dvars = 0.0
            if prev is not None:
                dvars = float(np.sqrt(np.mean((cleaned[..., t] - prev) ** 2)))
            prev = cleaned[..., t].copy()
            f.write(_json.dumps({"type": "volume_qc", "volume_idx": t, "fd": round(fd, 4),
                                 "dvars": round(dvars, 4), "preproc_ms": None}) + "\n")
    print(f"QC telemetry: {telemetry_path}")

    # 2) metric: two-region GLM diff from the cleaned ROI time series
    ra = region_series([cleaned[..., t] for t in range(n_vols)], masks["roi_a"])
    rb = region_series([cleaned[..., t] for t in range(n_vols)], masks["roi_b"])
    tid = {name: i for i, name in enumerate(ts.task_ids)}
    dm = np.zeros((n_vols, 5))
    starts = {}
    for i, b in enumerate(block_ids):
        if b in tid and b not in starts:
            starts[b] = i
    for name, s in starts.items():
        h = np.linspace(-0.5, 2.7, 14)
        dm[s:s + 14, tid[name]] = h
    metric = get_metric("two_regions_glm_diff", region_order="cminusf")
    mval, _, _ = metric.compute(np.column_stack([ra, rb]), dm)
    print("metric per task:", {t: round(float(v), 2) for t, v in zip(ts.task_ids, mval)})

    # 2b) presentation log: one stimulus event per presented block (the demo's
    # plan, written in the plugin's JSONL format for the Presentation strip)
    pres_path = os.path.join(args.out, "presentation.jsonl")
    with open(pres_path, "w") as f:
        import json as _json
        import time as _time
        t0 = _time.time()
        for k, b in enumerate(block_ids):
            if isinstance(b, str):
                f.write(_json.dumps({"type": "stimulus", "wall_start": round(t0 + k, 3),
                                     "duration": 14.0}) + "\n")
    print(f"presentation log: {pres_path}")

    # 3) search strategies on the task space + dashboard records
    surface = {tid: float(v) for tid, v in zip(ts.task_ids, mval)}
    engine = BenchmarkEngine(ts, surface=lambda x: surface[ts.task_ids[
        int(np.argmin(np.abs(grid - float(np.asarray(x).ravel()[0]))))]],
        noise_sd=0.05, strategy_names=args.strategies.split(","),
        seeds=(0,), burn_in=5, record_dir=args.out)
    records = engine.run(n_blocks=args.blocks)
    for r in records:
        print(f"{r['strategy']}: regret {r['final_cumulative_regret']:.2f}, "
              f"on-best {r['on_best_fraction']:.2f} -> {r['record_dir']}")
    print("\nOpen the offline GUI:")
    print(f"  python -m autoneuro_dashboard --replay {records[0]['record_dir']} "
          f"--telemetry {telemetry_path} --presentation {pres_path}")
    print("  then browse to http://127.0.0.1:8055")


if __name__ == "__main__":
    main()
