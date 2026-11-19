#!/usr/bin/env python3

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RectBivariateSpline

ROOT = Path(__file__).resolve().parents[1] / "recorded_runs" / "2026-03-20"
OUT = Path("figs/kappa_ablation.png")

RUNS = [
    ("results_20260320_125740", "Static $\\kappa = 50$",                 "#2166AC"),
    ("results_20260320_130916", "Linear decay  $\\kappa = 50(1-t/T)$",   "#4DAF4A"),
    ("results_20260320_132128", "Inv-log decay  $\\kappa = 50/\\ln(t+1)$", "#D6604D"),
]

CANDIDATE_COORDS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
TASK_SHORT = ["FT", "ST", "R", "LC", "HC"]
TASK_LABELS = ["fast\ntap", "slow\ntap", "rest", "low-opac\nchecker", "high-opac\nchecker"]
BURNIN_END = 5


def load_decisions(run_dir: Path) -> dict[int, dict]:
    dd = run_dir / "agent_decision_debug"
    out = {}
    for f in sorted(dd.glob("agent_decision_block*.json"),
                    key=lambda p: int(p.stem.split("block")[1])):
        d = json.loads(f.read_text())
        out[int(f.stem.split("block")[1])] = d
    return out


def load_coords(run_dir: Path) -> np.ndarray:
    c = pickle.load(open(run_dir / "visited_coords_data.pkl", "rb"))
    return np.array([float(x[0]) if hasattr(x, "__len__") else float(x) for x in c])


def build_gp_surface(decisions: dict[int, dict]):
    blocks = sorted(decisions.keys())
    mu = np.zeros((5, len(blocks)))
    for j, b in enumerate(blocks):
        mu[:, j] = decisions[b]["predictions"]["mu"]
    fine_x = np.linspace(-1.0, 1.0, 50)
    fine_y = np.linspace(blocks[0], blocks[-1], 80)
    Z = RectBivariateSpline(CANDIDATE_COORDS, blocks, mu, kx=3, ky=3)(fine_x, fine_y)
    Z = gaussian_filter(Z, sigma=(3, 3))
    lo, hi = Z.min(), Z.max()
    if hi - lo < 1e-12:
        hi = lo + 1e-12
    Z = (Z - lo) / (hi - lo)
    return fine_x, fine_y, Z


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(9.5, 9.0))
    gs = gridspec.GridSpec(3, 2, width_ratios=[1.3, 1],
                           hspace=0.45, wspace=0.30)
    cmap = plt.cm.viridis

    max_blocks = max(len(load_coords(ROOT / rd)) for rd, _, _ in RUNS)

    for row, (run_dir, title, color) in enumerate(RUNS):
        decisions = load_decisions(ROOT / run_dir)
        coords = load_coords(ROOT / run_dir)

        fine_x, fine_y, Z = build_gp_surface(decisions)

        ax3d = fig.add_subplot(gs[row, 0], projection="3d")
        X, Y = np.meshgrid(fine_x, fine_y, indexing="ij")
        ax3d.plot_surface(X, Y, Z,
                          facecolors=cmap(Normalize(0, 1)(Z)),
                          shade=True, alpha=0.9,
                          rstride=1, cstride=1, linewidth=0,
                          antialiased=True)
        ax3d.set_xticks(CANDIDATE_COORDS)
        ax3d.set_xticklabels(TASK_SHORT, fontsize=7)
        ax3d.set_ylabel("Block", fontsize=8, labelpad=3)
        ax3d.set_zlim(0, 1)
        ax3d.set_zticks([0, 0.5, 1])
        ax3d.tick_params(axis="both", labelsize=6, pad=2)
        ax3d.set_title(title, fontsize=10, color=color, pad=6)
        ax3d.view_init(elev=30, azim=-60)
        for a in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
            a.pane.fill = False
            a.pane.set_edgecolor("#cccccc")

        ax_tr = fig.add_subplot(gs[row, 1])
        blocks_traj = np.arange(1, len(coords) + 1)
        ax_tr.axvspan(0.5, BURNIN_END + 0.5, color="#888888", alpha=0.15, zorder=0)
        ax_tr.axvline(BURNIN_END + 0.5, ls="--", color="#333333", lw=0.6, alpha=0.4)
        ax_tr.plot(blocks_traj, coords, color=color, lw=1.2, alpha=0.85, zorder=2)
        ax_tr.scatter(blocks_traj, coords, color=color, s=18, zorder=3, edgecolor="k", lw=0.3)
        ax_tr.set_yticks(CANDIDATE_COORDS)
        ax_tr.set_yticklabels(TASK_LABELS, fontsize=7)
        ax_tr.set_ylim(-1.3, 1.3)
        ax_tr.set_xlim(0.5, max_blocks + 0.5)
        ax_tr.set_xlabel("Block", fontsize=8)
        ax_tr.set_title("Task trajectory", fontsize=10)
        ax_tr.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax_tr.tick_params(axis="both", labelsize=7)
        ax_tr.grid(alpha=0.25)

    fig.suptitle("Acquisition-$\\kappa$ configurability demonstration",
                 fontsize=12, fontweight="bold", y=0.995)

    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
