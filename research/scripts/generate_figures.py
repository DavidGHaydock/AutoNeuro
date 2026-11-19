#!/usr/bin/env python3

import json
import pickle
import re
from pathlib import Path

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import seaborn as sns

warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")

RESULTS_DIR = Path(__file__).resolve().parents[1] / "recorded_runs"
OUTPUT_DIR = Path("figs")
ATLAS_PATH = Path("Data/mask/visual_motor_two_region_atlas.nii.gz")
MNI_PATH = Path("Data/standardImage/MNI152_T1_2mm.nii.gz")

RUNS = {
    "subj1": {"v1-m1": "results_20260209_173832", "m1-v1": "results_20260209_174915"},
    "subj2": {"v1-m1": "results_20260209_182214", "m1-v1": "results_20260209_181051"},
    "subj3": {"v1-m1": "results_20260210_172911", "m1-v1": "results_20260210_173957"},
    "subj4": {"v1-m1": "results_20260210_180108", "m1-v1": "results_20260210_181145"},
}
SESSION_MAP = {
    "subj1": "2026-02-09", "subj2": "2026-02-09",
    "subj3": "2026-02-10", "subj4": "2026-02-10",
}
SUBJECTS = ["subj1", "subj2", "subj3", "subj4"]
CONDITIONS = ["v1-m1", "m1-v1"]

SUBJECT_COLORS = {
    "subj1": "#2166AC", "subj2": "#D6604D",
    "subj3": "#4393C3", "subj4": "#B2182B",
}
SUBJECT_LABELS = {
    "subj1": "Subj 1", "subj2": "Subj 2",
    "subj3": "Subj 3", "subj4": "Subj 4",
}
SUBJECT_LINESTYLES = {
    "subj1": "-", "subj2": "--", "subj3": "-.", "subj4": ":",
}
CONDITION_COLORS = {"v1-m1": "#2166AC", "m1-v1": "#D6604D"}
CONDITION_LABELS = {
    "v1-m1": r"Maximising $z_{V1} - z_{M1}$",
    "m1-v1": r"Maximising $z_{M1} - z_{V1}$",
}

COORD_TO_TASK = {
    -1.0: "fast_tap",
    -0.5: "slow_tap",
     0.0: "rest",
     0.5: "low_opac_checker",
     1.0: "high_opac_checker",
}
TASK_TO_COORD = {v: k for k, v in COORD_TO_TASK.items()}
CANDIDATE_COORDS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])

TASK_LABELS_DISPLAY = {
    "fast_tap": "Fast tap",
    "slow_tap": "Slow tap",
    "rest": "Rest",
    "low_opac_checker": "Low checker",
    "high_opac_checker": "High checker",
}

TASK_COLORS = {
    "fast_tap":          "#E64B35",
    "slow_tap":          "#F39B7F",
    "rest":              "#8491B4",
    "low_opac_checker":  "#91D1C2",
    "high_opac_checker": "#3C5488",
}

ORDERED_TASKS = ["fast_tap", "slow_tap", "rest", "low_opac_checker", "high_opac_checker"]

sns.set_theme(style="white", context="paper", font_scale=1.1,
              rc={
                  "font.family": "sans-serif",
                  "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                  "figure.dpi": 300,
                  "savefig.dpi": 300,
                  "savefig.bbox": "tight",
                  "savefig.pad_inches": 0.15,
                  "axes.linewidth": 0.6,
                  "axes.edgecolor": "#333333",
                  "axes.spines.top": False,
                  "axes.spines.right": False,
                  "axes.spines.left": True,
                  "axes.spines.bottom": True,
                  "xtick.major.width": 0.6,
                  "ytick.major.width": 0.6,
                  "xtick.major.size": 5,
                  "ytick.major.size": 5,
                  "xtick.minor.size": 3,
                  "ytick.minor.size": 3,
                  "xtick.direction": "out",
                  "ytick.direction": "out",
                  "xtick.major.width": 0.8,
                  "ytick.major.width": 0.8,
                  "xtick.major.pad": 4,
                  "ytick.major.pad": 4,
                  "xtick.bottom": True,
                  "xtick.top": False,
                  "ytick.left": True,
                  "ytick.right": False,
                  "pdf.fonttype": 42,
                  "ps.fonttype": 42,
              })

C_BLUE = "#89B4D4"
C_BLUE_DARK = "#5B8DB8"
C_GREEN = "#8FBC8F"
C_GREEN_DARK = "#6B9E6B"
C_TEAL = "#7EC8C8"
C_MINT = "#A8D8C0"

BURNIN_END = 5


def get_run_path(subj: str, cond: str) -> Path:
    """Get path for a specific subject and condition."""
    return RESULTS_DIR / SESSION_MAP[subj] / RUNS[subj][cond]


def get_runs_by_condition() -> dict[str, list[tuple[str, Path]]]:
    """Return {'v1-m1': [('subj1', Path), ...], 'm1-v1': [...]}."""
    result = {"v1-m1": [], "m1-v1": []}
    for subj in SUBJECTS:
        for cond in CONDITIONS:
            p = get_run_path(subj, cond)
            if p.exists():
                result[cond].append((subj, p))
            else:
                print(f"  WARNING: {p} not found, skipping")
    n = sum(len(v) for v in result.values())
    print(f"Found {n} runs ({len(result['v1-m1'])} v1-m1, {len(result['m1-v1'])} m1-v1)")
    return result


def get_all_runs() -> list[Path]:
    """Return flat list of all run paths."""
    runs = []
    for subj in SUBJECTS:
        for cond in CONDITIONS:
            p = get_run_path(subj, cond)
            if p.exists():
                runs.append(p)
    return runs


def is_degenerate_gp(run: Path, threshold: float = 0.9) -> bool:
    """Check if the GP in the last block is degenerate (noise-dominated)."""
    decisions = load_agent_decisions(run)
    if not decisions:
        return False
    last_block = max(decisions.keys())
    noise = decisions[last_block]["kernel"]["interpreted"]["noise_level"]
    return noise > threshold


def spectral_entropy(signal: np.ndarray) -> float:
    """Normalised spectral entropy of a 1D signal (0 = pure tone, 1 = white noise)."""
    signal = signal - np.mean(signal)
    if len(signal) < 4 or np.std(signal) < 1e-10:
        return np.nan
    psd = np.abs(np.fft.rfft(signal)) ** 2
    psd = psd[1:]
    total = psd.sum()
    if total < 1e-20:
        return np.nan
    psd = psd / total
    psd = psd[psd > 0]
    if len(psd) <= 1:
        return np.nan
    return -np.sum(psd * np.log(psd)) / np.log(len(psd))


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def sem(arr, axis=0):
    """Standard error of the mean, ignoring NaN."""
    n = np.sum(~np.isnan(arr), axis=axis)
    n = np.where(n == 0, 1, n)
    return np.nanstd(arr, axis=axis, ddof=1) / np.sqrt(n)


def panel_label(ax, label, x=-0.12, y=1.08):
    """Add bold panel label (A, B, C, …) to an axes."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left")


def parse_preprocessing_times(run: Path) -> list[float]:
    """Extract per-volume preprocessing times from Acquisition.log."""
    log = run / "logs" / "Acquisition.log"
    times = []
    pattern = re.compile(r"Preprocessing volume \d+ took ([\d.]+)s")
    with open(log) as f:
        for line in f:
            if "Initial preprocessing" in line:
                continue
            m = pattern.search(line)
            if m:
                times.append(float(m.group(1)))
    return times


def parse_metric_computation_times(run: Path) -> list[float]:
    """Extract per-block metric computation times from MetricsCalculator.log."""
    log = run / "logs" / "MetricsCalculator.log"
    times = []
    pattern = re.compile(r"computed in ([\d.]+)s")
    with open(log) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                times.append(float(m.group(1)))
    return times


def parse_volume_arrival_times(run: Path) -> list[float]:
    """Extract volume arrival timestamps (seconds) from Acquisition.log."""
    log = run / "logs" / "Acquisition.log"
    pattern = re.compile(r"Volume \d+ arrived from scanner at ([\d.]+)s")
    arrivals = []
    with open(log) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                arrivals.append(float(m.group(1)))
    return arrivals


def parse_agent_decision_times(run: Path) -> list[float]:
    """Extract per-block agent decision times (ms) from Main.log."""
    from datetime import datetime
    log = run / "logs" / "Main.log"
    ts_fmt = "%Y-%m-%d %H:%M:%S,%f"
    times = []
    with open(log) as f:
        lines = f.readlines()
    for i in range(len(lines) - 1):
        if "Agent-driven task selection" in lines[i] and "next coord" in lines[i + 1]:
            t1 = datetime.strptime(lines[i].split(" - ")[0].strip(), ts_fmt)
            t2 = datetime.strptime(lines[i + 1].split(" - ")[0].strip(), ts_fmt)
            times.append((t2 - t1).total_seconds() * 1000)
    return times


def load_run_pkl_data(run: Path) -> dict:
    """Load pickle data for a single run."""
    data = {}
    data["coords"] = load_pickle(run / "visited_coords_data.pkl")
    data["metrics"] = load_pickle(run / "visited_metrics_data.pkl")
    data["block_ids"] = load_pickle(run / "block_ids_data.pkl")
    data["task_names"] = load_pickle(run / "task_names_data.pkl")
    data["m1_v1"] = load_pickle(run / "m1_v1_data.pkl")
    return data


def load_agent_decisions(run: Path) -> dict[int, dict]:
    """Load agent decision JSON files keyed by block number."""
    decisions = {}
    for fpath in sorted(run.glob("agent_decision_debug/agent_decision_block*.json")):
        block_num = int(re.search(r"block(\d+)", fpath.name).group(1))
        with open(fpath) as f:
            decisions[block_num] = json.load(f)
    return decisions


def figure_system_benchmark(runs: list[Path]):
    from scipy.stats import gaussian_kde

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.55, wspace=0.50)

    ax = axes[0, 0]
    panel_label(ax, "A")

    all_preproc_ms = []
    for run in runs:
        t = parse_preprocessing_times(run)
        all_preproc_ms.extend([v * 1000 for v in t])
    all_preproc_ms = np.array(all_preproc_ms)
    overall_mean = np.mean(all_preproc_ms)

    sns.kdeplot(all_preproc_ms, ax=ax, fill=True, color=C_BLUE, alpha=0.4,
                linewidth=1.8, bw_adjust=0.5, edgecolor=C_BLUE_DARK)
    ax.axvline(overall_mean, ls="-", color="#333333", lw=0.9, zorder=3)

    ax.set_xlabel("Preprocessing time (ms)")
    ax.set_ylabel("Density")
    ax.set_xlim(all_preproc_ms.min() - 5, all_preproc_ms.max() + 10)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_yticklabels([])
    ax.text(overall_mean + 1.5, 0.90, f"Mean: {overall_mean:.0f} ms",
            fontsize=7.5, va="top", transform=ax.get_xaxis_transform())

    ax = axes[0, 1]
    panel_label(ax, "B")

    all_metric_times = []
    for run in runs:
        t = parse_metric_computation_times(run)
        all_metric_times.append(t)

    min_len = min(len(t) for t in all_metric_times)
    arr = np.array([t[:min_len] for t in all_metric_times])
    block_nums = np.arange(1, min_len + 1)
    mean_t = np.mean(arr, axis=0) * 1000
    sem_t = sem(arr, axis=0) * 1000

    ax.fill_between(block_nums, mean_t - sem_t, mean_t + sem_t,
                    color=C_BLUE, alpha=0.3)
    ax.plot(block_nums, mean_t, color=C_BLUE_DARK, lw=1.8)

    ax.axvspan(0.5, BURNIN_END + 0.5, color="#FFCCCC", alpha=0.3, zorder=0)
    ax.text((1 + BURNIN_END) / 2, 0.95, "Burn-in", ha="center", va="top",
            fontsize=7, color="#CC3333", fontstyle="italic",
            transform=ax.get_xaxis_transform())

    ax.set_xlabel("Block number")
    ax.set_ylabel("GLM computation time (ms)")
    ax.set_xlim(1, min_len)
    ax.set_ylim(0, np.max(mean_t) * 1.15)
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))

    ax = axes[1, 0]
    panel_label(ax, "C")

    all_agent_times = []
    for run in runs:
        t = parse_agent_decision_times(run)
        all_agent_times.append(t)

    min_agent_len = min(len(t) for t in all_agent_times)
    arr_agent = np.array([t[:min_agent_len] for t in all_agent_times])
    agent_block_nums = np.arange(BURNIN_END + 1, BURNIN_END + 1 + min_agent_len)
    mean_agent = np.mean(arr_agent, axis=0)
    sem_agent = sem(arr_agent, axis=0)

    ax.fill_between(agent_block_nums, mean_agent - sem_agent,
                    mean_agent + sem_agent, color=C_GREEN, alpha=0.3)
    ax.plot(agent_block_nums, mean_agent, color=C_GREEN_DARK, lw=1.8)

    ax.set_xlabel("Block number")
    ax.set_ylabel("Agent decision time (ms)")
    ax.set_xlim(agent_block_nums[0], agent_block_nums[-1])
    ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    ax = axes[1, 1]
    panel_label(ax, "D")

    mean_preproc = np.mean(all_preproc_ms)
    mean_metric = np.mean([np.mean(t) for t in all_metric_times]) * 1000
    mean_agent_t = np.mean([np.mean(t) for t in all_agent_times])

    components = [mean_preproc, mean_metric, mean_agent_t]
    labels = ["Preprocessing", "GLM", "Agent"]
    bar_colors = [C_BLUE, C_BLUE, C_GREEN]

    x_pos = np.arange(len(components))
    bars = ax.bar(x_pos, components, color=bar_colors, width=0.6,
                  edgecolor="white", linewidth=0.8, zorder=3)

    for bar, val in zip(bars, components):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{val:.0f} ms", ha="center", va="bottom", fontsize=7.5)

    ax.axhline(1000, ls="--", color="#555555", lw=0.8, zorder=2)
    ax.text(len(components) - 0.5, 1010, "TR = 1000 ms",
            ha="right", va="bottom", fontsize=7, color="#555555")

    total = sum(components)
    ax.text(0.97, 0.52,
            f"Total: {total:.0f} ms ({total / 1000 * 100:.1f}% of TR)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=C_MINT,
                      edgecolor="#aaaaaa", alpha=0.6, linewidth=0.4))

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Time (ms)")
    ax.set_ylim(0, 1100)

    out = OUTPUT_DIR / "system_benchmark.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


def figure_optimiser_trajectory(runs_by_cond: dict[str, list[tuple[str, Path]]]):
    """Optimiser trajectory split by condition — two vertically stacked panels."""
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.5), sharex=True,
                              gridspec_kw={"hspace": 0.25})
    task_labels = [TASK_LABELS_DISPLAY[COORD_TO_TASK[c]] for c in CANDIDATE_COORDS]

    rng = np.random.default_rng(42)
    max_blocks = 0

    for ax, cond in zip(axes, CONDITIONS):
        panel_label(ax, "A" if cond == "v1-m1" else "B")
        ax.set_title(CONDITION_LABELS[cond], fontsize=9, pad=4)

        for subj, run_path in runs_by_cond[cond]:
            data = load_run_pkl_data(run_path)
            coords = np.array([c[0] for c in data["coords"]])
            blocks = np.arange(1, len(coords) + 1)
            max_blocks = max(max_blocks, len(coords))
            color = SUBJECT_COLORS[subj]

            jitter_x = rng.uniform(-0.15, 0.15, size=len(blocks))
            jitter_y = rng.uniform(-0.06, 0.06, size=len(coords))
            ax.scatter(blocks + jitter_x, coords + jitter_y, color=color,
                       s=20, alpha=0.8, edgecolors="white", linewidths=0.3,
                       zorder=2, label=SUBJECT_LABELS[subj])

        ax.axvspan(0.5, BURNIN_END, color=C_BLUE, alpha=0.08, zorder=0)
        ax.axvline(BURNIN_END, ls="--", color="#333333", lw=0.8,
                   alpha=0.6, zorder=1)

        ax.set_yticks(CANDIDATE_COORDS)
        ax.set_yticklabels(task_labels)
        ax.set_ylim(-1.4, 1.4)
        ax.set_ylabel("Task")

    axes[0].text((1 + BURNIN_END) / 2 - 0.25, -1.25, "burn-in",
                 ha="center", fontsize=7, color="#555555", fontstyle="italic")

    axes[-1].set_xlim(0.5, max_blocks + 0.5)
    axes[-1].set_xlabel("Block number")
    axes[-1].xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    handles = [Line2D([0], [0], marker="o", color="w", markersize=5,
                      markerfacecolor=SUBJECT_COLORS[s],
                      label=SUBJECT_LABELS[s]) for s in SUBJECTS]
    axes[0].legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left",
                   frameon=True, framealpha=0.9, edgecolor="#cccccc",
                   fontsize=7, handlelength=1.5)
    fig.subplots_adjust(right=0.84)

    out = OUTPUT_DIR / "optimiser_trajectory.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


def _build_gp_surface(decisions: dict[int, dict]):
    """Build smoothed GP posterior surface from agent decisions."""
    from scipy.ndimage import gaussian_filter
    from scipy.interpolate import RectBivariateSpline

    fine_x = np.linspace(-1.0, 1.0, 50)
    blocks = sorted(decisions.keys())
    mu = np.zeros((5, len(blocks)))
    for j, b in enumerate(blocks):
        mu[:, j] = decisions[b]["predictions"]["mu"]
    mu = -mu

    fine_y = np.linspace(blocks[0], blocks[-1], 80)
    Z = RectBivariateSpline(
        CANDIDATE_COORDS, blocks, mu, kx=3, ky=3
    )(fine_x, fine_y)
    Z = gaussian_filter(Z, sigma=(3, 3))
    lo, hi = Z.min(), Z.max()
    is_flat = (hi - lo) < 1e-6
    if hi - lo < 1e-12:
        hi = lo + 1e-12
    Z = (Z - lo) / (hi - lo)
    return fine_x, fine_y, Z, is_flat


def _style_3d_axes(ax3d, task_short, title):
    """Apply consistent styling to a 3D GP surface axes."""
    ax3d.set_xticks(CANDIDATE_COORDS)
    ax3d.set_xticklabels(task_short, fontsize=7)
    ax3d.set_ylabel("Block", fontsize=8, labelpad=3)
    ax3d.set_zlabel("")
    ax3d.set_zlim(0, 1)
    ax3d.set_zticks([0, 0.5, 1])
    ax3d.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}"))
    ax3d.zaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}"))
    ax3d.tick_params(axis="x", labelsize=7, pad=2)
    ax3d.tick_params(axis="y", labelsize=7, pad=2)
    ax3d.tick_params(axis="z", labelsize=6, pad=2)
    ax3d.set_title(title, fontsize=9, pad=4)
    ax3d.view_init(elev=30, azim=-60)
    for a in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        a.pane.fill = False
        a.pane.set_edgecolor("#cccccc")
        a._axinfo["grid"]["linewidth"] = 0.3
        a._axinfo["grid"]["color"] = (0.7, 0.7, 0.7, 0.4)


def figure_gp_posterior(runs_by_cond: dict[str, list[tuple[str, Path]]]):
    """Per-run GP Posterior — 3D surface + trajectory, with condition labels."""
    from matplotlib.colors import Normalize

    task_short = ["FT", "ST", "R", "LC", "HC"]
    task_labels = [TASK_LABELS_DISPLAY[COORD_TO_TASK[c]] for c in CANDIDATE_COORDS]
    cmap = plt.cm.viridis

    max_blocks = 0
    for cond_runs in runs_by_cond.values():
        for _, run_path in cond_runs:
            data = load_run_pkl_data(run_path)
            max_blocks = max(max_blocks, len(data["coords"]))

    cond_titles = {
        "v1-m1": r"$z_{V1} - z_{M1}$",
        "m1-v1": r"$z_{M1} - z_{V1}$",
    }

    for cond, cond_runs in runs_by_cond.items():
        for subj, run_path in cond_runs:
            decisions = load_agent_decisions(run_path)
            data = load_run_pkl_data(run_path)
            color = SUBJECT_COLORS[subj]
            degenerate = is_degenerate_gp(run_path)

            fine_x, fine_y, Z, is_flat = _build_gp_surface(decisions)

            fig = plt.figure(figsize=(8.0, 3.2))
            gs_run = gridspec.GridSpec(1, 2, width_ratios=[1.3, 1], wspace=0.30)

            ax3d = fig.add_subplot(gs_run[0, 0], projection="3d")
            X, Y = np.meshgrid(fine_x, fine_y, indexing="ij")
            ax3d.plot_surface(X, Y, Z,
                              facecolors=cmap(Normalize(0, 1)(Z)),
                              shade=True, alpha=0.9,
                              rstride=1, cstride=1, linewidth=0,
                              antialiased=True)
            title = f"{SUBJECT_LABELS[subj]} — {cond_titles[cond]}"
            _style_3d_axes(ax3d, task_short, title)

            if degenerate:
                ax3d.text2D(0.02, 0.02, "GP collapsed — noise dominated",
                            transform=ax3d.transAxes, fontsize=7,
                            color="#CC0000", fontstyle="italic")

            ax_tr = fig.add_subplot(gs_run[0, 1])
            coords = np.array([c[0] for c in data["coords"]])
            blocks_traj = np.arange(1, len(coords) + 1)

            ax_tr.axvspan(0.5, BURNIN_END + 0.5, color=C_BLUE, alpha=0.08, zorder=0)
            ax_tr.axvline(BURNIN_END + 0.5, ls="--", color="#333333", lw=0.6,
                          alpha=0.4, zorder=1)
            ax_tr.plot(blocks_traj, coords, color=color, lw=1.2, alpha=0.8, zorder=2)

            ax_tr.set_yticks(CANDIDATE_COORDS)
            ax_tr.set_yticklabels(task_labels, fontsize=7)
            ax_tr.set_ylim(-1.3, 1.3)
            ax_tr.set_xlim(0.5, max_blocks + 0.5)
            ax_tr.set_xlabel("Block number", fontsize=8)
            ax_tr.set_ylabel("Task", fontsize=8)
            ax_tr.set_title(f"Task trajectory — {SUBJECT_LABELS[subj]}", fontsize=9)
            ax_tr.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax_tr.tick_params(axis="both", labelsize=7)

            fname = f"gp_posterior_{subj}_{cond}.png"
            out = OUTPUT_DIR / fname
            fig.savefig(out)
            plt.close(fig)
            print(f"  Saved {out}")


def figure_gp_posterior_grid(runs_by_cond: dict[str, list[tuple[str, Path]]]):
    """Summary GP Posterior Grid — 4 subjects × 2 conditions."""
    from matplotlib.colors import Normalize

    task_short = ["FT", "ST", "R", "LC", "HC"]
    cmap = plt.cm.viridis

    fig = plt.figure(figsize=(9, 11))
    gs = gridspec.GridSpec(4, 2, hspace=0.35, wspace=0.25,
                           left=0.08, right=0.95, top=0.93, bottom=0.03)

    for j, cond in enumerate(CONDITIONS):
        fig.text(0.08 + j * 0.47 + 0.22, 0.96, CONDITION_LABELS[cond],
                 ha="center", fontsize=10, fontweight="bold")

    for i, subj in enumerate(SUBJECTS):
        fig.text(0.02, 0.93 - i * 0.225 - 0.09, SUBJECT_LABELS[subj],
                 ha="center", va="center", fontsize=10, fontweight="bold",
                 rotation=90)

        for j, cond in enumerate(CONDITIONS):
            run_path = get_run_path(subj, cond)
            if not run_path.exists():
                continue
            decisions = load_agent_decisions(run_path)
            degenerate = is_degenerate_gp(run_path)
            fine_x, fine_y, Z, is_flat = _build_gp_surface(decisions)

            ax = fig.add_subplot(gs[i, j], projection="3d")
            X, Y = np.meshgrid(fine_x, fine_y, indexing="ij")
            ax.plot_surface(X, Y, Z,
                            facecolors=cmap(Normalize(0, 1)(Z)),
                            shade=True, alpha=0.9,
                            rstride=1, cstride=1, linewidth=0,
                            antialiased=True)
            _style_3d_axes(ax, task_short, "")
            ax.tick_params(axis="x", labelsize=5)
            ax.tick_params(axis="y", labelsize=5)
            ax.tick_params(axis="z", labelsize=5)

            if degenerate:
                ax.text2D(0.02, 0.02, "DEGENERATE",
                          transform=ax.transAxes, fontsize=7,
                          color="#CC0000", fontweight="bold")

    out = OUTPUT_DIR / "gp_posterior_grid.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


def figure_kernel_evolution(runs_by_cond: dict[str, list[tuple[str, Path]]]):
    """Kernel hyperparameter evolution over blocks for all 8 runs."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    fig.subplots_adjust(wspace=0.35, left=0.06, right=0.92)

    panel_names = ["A", "B", "C"]
    y_labels = ["Noise level", "Signal amplitude", "Log marginal likelihood"]
    thresholds = [1.0, None, None]

    for ax, pname, ylabel in zip(axes, panel_names, y_labels):
        panel_label(ax, pname)
        ax.set_xlabel("Block number")
        ax.set_ylabel(ylabel)

    for cond, cond_runs in runs_by_cond.items():
        for subj, run_path in cond_runs:
            decisions = load_agent_decisions(run_path)
            if not decisions:
                continue
            blocks = sorted(decisions.keys())
            noise_levels = []
            constant_values = []
            lmls = []
            for b in blocks:
                d = decisions[b]
                noise_levels.append(d["kernel"]["interpreted"]["noise_level"])
                constant_values.append(np.exp(d["kernel"]["theta"][1]))
                lmls.append(d["log_marginal_likelihood"])

            color = CONDITION_COLORS[cond]
            ls = SUBJECT_LINESTYLES[subj]
            label = f"{SUBJECT_LABELS[subj]} ({cond})"

            for ax, vals in zip(axes, [noise_levels, constant_values, lmls]):
                ax.plot(blocks, vals, color=color, ls=ls, lw=1.2,
                        alpha=0.8, label=label)

    axes[0].axhline(1.0, ls="--", color="#555555", lw=0.7, alpha=0.6)
    axes[0].text(axes[0].get_xlim()[1], 1.01, "fully degenerate",
                 ha="right", va="bottom", fontsize=6, color="#555555")

    axes[1].axhline(1e-5, ls="--", color="#555555", lw=0.7, alpha=0.6)
    axes[1].set_yscale("log")
    axes[1].text(axes[1].get_xlim()[1], 1.2e-5, "lower bound",
                 ha="right", va="bottom", fontsize=6, color="#555555")

    for ax in axes:
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=6.5,
               frameon=True, framealpha=0.9, edgecolor="#cccccc")

    out = OUTPUT_DIR / "kernel_evolution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def figure_signal_complexity(runs_by_cond: dict[str, list[tuple[str, Path]]]):
    """Signal complexity diagnostics."""
    fig, (ax_ent, ax_var) = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.subplots_adjust(wspace=0.35)
    panel_label(ax_ent, "A")
    panel_label(ax_var, "B")

    entropy_data = {t: {"M1": [], "V1": []} for t in ORDERED_TASKS}
    for cond_runs in runs_by_cond.values():
        for _, run_path in cond_runs:
            data = load_run_pkl_data(run_path)
            block_ids = data["block_ids"]
            m1_v1 = data["m1_v1"]
            coords = data["coords"]
            n_blocks = len(coords)
            for b in range(1, n_blocks + 1):
                mask = [bid == b for bid in block_ids]
                m1_ts = np.array([m1_v1[i][0, 0] for i in range(len(mask)) if mask[i]])
                v1_ts = np.array([m1_v1[i][1, 0] for i in range(len(mask)) if mask[i]])
                if len(m1_ts) < 4:
                    continue
                task = COORD_TO_TASK[coords[b - 1][0]]
                entropy_data[task]["M1"].append(spectral_entropy(m1_ts))
                entropy_data[task]["V1"].append(spectral_entropy(v1_ts))

    positions_m1, positions_v1 = [], []
    ticks, tick_labels = [], []
    region_colors = {"M1": "#E64B35", "V1": "#3C5488"}
    width = 0.35
    for i, t in enumerate(ORDERED_TASKS):
        x = i * 1.2
        positions_m1.append(x - width / 2 - 0.02)
        positions_v1.append(x + width / 2 + 0.02)
        ticks.append(x)
        tick_labels.append(TASK_LABELS_DISPLAY[t])

    for region, positions, color in [("M1", positions_m1, region_colors["M1"]),
                                      ("V1", positions_v1, region_colors["V1"])]:
        box_data = [np.array(entropy_data[t][region]) for t in ORDERED_TASKS]
        box_data = [d[~np.isnan(d)] for d in box_data]
        bp = ax_ent.boxplot(box_data, positions=positions, widths=width,
                            patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.4)
        for element in ["whiskers", "caps", "medians"]:
            for line in bp[element]:
                line.set_color(color)
                line.set_linewidth(0.8)

    ax_ent.set_xticks(ticks)
    ax_ent.set_xticklabels(tick_labels, fontsize=7)
    ax_ent.set_ylabel("Spectral entropy")
    ax_ent.set_xlabel("Task condition")
    legend_handles = [mpatches.Patch(facecolor=region_colors[r], alpha=0.4, label=r)
                      for r in ["M1", "V1"]]
    ax_ent.legend(handles=legend_handles, fontsize=7, loc="upper right")

    cond_task_metrics = {cond: {t: [] for t in ORDERED_TASKS} for cond in CONDITIONS}
    for cond, cond_runs in runs_by_cond.items():
        for _, run_path in cond_runs:
            data = load_run_pkl_data(run_path)
            metrics = data["metrics"]
            coords = [c[0] for c in data["coords"]]
            for coord, m_val in zip(coords, metrics):
                cond_task_metrics[cond][COORD_TO_TASK[coord]].append(m_val)

    positions_c1, positions_c2 = [], []
    ticks2, tick_labels2 = [], []
    for i, t in enumerate(ORDERED_TASKS):
        x = i * 1.2
        positions_c1.append(x - width / 2 - 0.02)
        positions_c2.append(x + width / 2 + 0.02)
        ticks2.append(x)
        tick_labels2.append(TASK_LABELS_DISPLAY[t])

    for cond, positions, color in [("v1-m1", positions_c1, CONDITION_COLORS["v1-m1"]),
                                    ("m1-v1", positions_c2, CONDITION_COLORS["m1-v1"])]:
        box_data = [np.array(cond_task_metrics[cond][t]) for t in ORDERED_TASKS]
        bp = ax_var.boxplot(box_data, positions=positions, widths=width,
                            patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.4)
        for element in ["whiskers", "caps", "medians"]:
            for line in bp[element]:
                line.set_color(color)
                line.set_linewidth(0.8)
        rng = np.random.default_rng(42 if cond == "v1-m1" else 99)
        for pos, t in zip(positions, ORDERED_TASKS):
            vals = np.array(cond_task_metrics[cond][t])
            if len(vals) > 0:
                jitter = rng.uniform(-0.08, 0.08, size=len(vals))
                ax_var.scatter(np.full_like(vals, pos) + jitter, vals,
                               color=color, s=10, alpha=0.5, edgecolors="none",
                               zorder=5)

    ax_var.set_xticks(ticks2)
    ax_var.set_xticklabels(tick_labels2, fontsize=7)
    ax_var.set_ylabel("Metric value")
    ax_var.set_xlabel("Task condition")
    ax_var.axhline(0, color="grey", lw=0.5, ls="-", alpha=0.4)
    legend_handles2 = [mpatches.Patch(facecolor=CONDITION_COLORS[c], alpha=0.4,
                                       label=CONDITION_LABELS[c])
                       for c in CONDITIONS]
    ax_var.legend(handles=legend_handles2, fontsize=6, loc="upper left")

    out = OUTPUT_DIR / "signal_complexity.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


def figure_neural_diff(runs_by_cond: dict[str, list[tuple[str, Path]]]):
    """Adaptive Maximisation of Regional Contrast — split by condition."""
    metric_labels = {
        "v1-m1": r"Metric ($z_{V1} - z_{M1}$)",
        "m1-v1": r"Metric ($z_{M1} - z_{V1}$)",
    }

    fig = plt.figure(figsize=(7.5, 8.5))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1, 1.1], hspace=0.35,
                           left=0.10, right=0.88)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)
    ax_bar = fig.add_subplot(gs[2])

    panel_label(ax_top, "A", y=1.12)
    panel_label(ax_bar, "B")

    cond_axes = {"v1-m1": ax_top, "m1-v1": ax_bot}
    max_blocks = 0
    rng_ts = np.random.default_rng(99)

    for cond in CONDITIONS:
        ax = cond_axes[cond]
        ax.set_title(CONDITION_LABELS[cond], fontsize=8, pad=3)
        cond_runs = runs_by_cond[cond]

        cond_metrics = []
        cond_tasks = []
        for subj, run_path in cond_runs:
            data = load_run_pkl_data(run_path)
            metrics = data["metrics"]
            coords = [c[0] for c in data["coords"]]
            tasks = [COORD_TO_TASK[c] for c in coords]
            cond_metrics.append(metrics)
            cond_tasks.append(tasks)
            max_blocks = max(max_blocks, len(metrics))

        for metrics, tasks in zip(cond_metrics, cond_tasks):
            for b_idx, (m_val, task) in enumerate(zip(metrics, tasks)):
                jx = rng_ts.uniform(-0.2, 0.2)
                ax.scatter(b_idx + 1 + jx, m_val,
                           color=TASK_COLORS[task], s=14, alpha=0.55,
                           edgecolors="none", zorder=2)

        cond_max = max(len(m) for m in cond_metrics)
        padded = np.full((len(cond_metrics), cond_max), np.nan)
        for i, m in enumerate(cond_metrics):
            padded[i, :len(m)] = m
        block_nums = np.arange(1, cond_max + 1)
        mean_m = np.nanmean(padded, axis=0)
        sem_m = sem(padded, axis=0)
        ax.plot(block_nums, mean_m, color="#333333", lw=1.5, zorder=3, alpha=0.8)
        ax.fill_between(block_nums, mean_m - sem_m, mean_m + sem_m,
                         color="#333333", alpha=0.15, zorder=2)

        ax.axvline(BURNIN_END + 0.5, ls="--", color="grey", lw=0.8, alpha=0.6)
        ax.set_ylabel(metric_labels[cond], fontsize=8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    task_handles = [Line2D([0], [0], marker="o", color="w", markersize=5,
                           markerfacecolor=TASK_COLORS[t],
                           label=TASK_LABELS_DISPLAY[t])
                    for t in ORDERED_TASKS]
    ax_top.legend(handles=task_handles, loc="upper left", frameon=True,
                  framealpha=0.9, edgecolor="grey", fontsize=6,
                  ncol=3, columnspacing=0.8, handletextpad=0.3, borderpad=0.3)

    ax_top.set_xlim(0.5, max_blocks + 0.5)
    ax_bot.set_xlabel("Block number")
    plt.setp(ax_top.get_xticklabels(), visible=False)

    cond_task_metrics = {cond: {t: [] for t in ORDERED_TASKS} for cond in CONDITIONS}
    for cond, cond_runs in runs_by_cond.items():
        for _, run_path in cond_runs:
            data = load_run_pkl_data(run_path)
            metrics = data["metrics"]
            coords = [c[0] for c in data["coords"]]
            for coord, m_val in zip(coords, metrics):
                cond_task_metrics[cond][COORD_TO_TASK[coord]].append(m_val)

    width = 0.35
    x_base = np.arange(len(ORDERED_TASKS))
    offsets = {"v1-m1": -width / 2 - 0.02, "m1-v1": width / 2 + 0.02}

    for cond in CONDITIONS:
        means, sems_b = [], []
        for t in ORDERED_TASKS:
            vals = np.array(cond_task_metrics[cond][t])
            means.append(np.mean(vals) if len(vals) > 0 else 0)
            sems_b.append(np.std(vals, ddof=1) / np.sqrt(len(vals))
                          if len(vals) > 1 else 0)
        x = x_base + offsets[cond]
        ax_bar.bar(x, means, yerr=sems_b, capsize=3,
                   color=CONDITION_COLORS[cond], width=width, alpha=0.6,
                   edgecolor="white", linewidth=0.5,
                   error_kw=dict(lw=0.8, capthick=0.8),
                   label=CONDITION_LABELS[cond])

        rng = np.random.default_rng(42 if cond == "v1-m1" else 99)
        for i, t in enumerate(ORDERED_TASKS):
            vals = np.array(cond_task_metrics[cond][t])
            if len(vals) > 0:
                jitter = rng.uniform(-0.08, 0.08, size=len(vals))
                ax_bar.scatter(np.full_like(vals, x[i]) + jitter, vals,
                               color=CONDITION_COLORS[cond], edgecolors="black",
                               linewidths=0.2, s=10, alpha=0.5, zorder=5)

    ax_bar.set_xticks(x_base)
    ax_bar.set_xticklabels([TASK_LABELS_DISPLAY[t] for t in ORDERED_TASKS], fontsize=7)
    ax_bar.set_ylabel("Metric value")
    ax_bar.axhline(0, color="grey", lw=0.5, ls="-", alpha=0.4)
    ax_bar.legend(fontsize=6, loc="upper left")

    out = OUTPUT_DIR / "neural_diff.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    runs_by_cond = get_runs_by_condition()
    all_runs = get_all_runs()

    print("Generating figures...")
    figure_system_benchmark(all_runs)
    figure_optimiser_trajectory(runs_by_cond)
    figure_gp_posterior(runs_by_cond)
    figure_gp_posterior_grid(runs_by_cond)
    figure_kernel_evolution(runs_by_cond)
    figure_signal_complexity(runs_by_cond)
    figure_neural_diff(runs_by_cond)
    print("Done.")


if __name__ == "__main__":
    main()
