"""Compare agents offline, without a scanner.

A session is simulated block by block. The agent picks a task and gets back a value, either drawn from
the values that task gave in one of the February runs (replay) or from a made-up response curve plus
noise (synthetic). Regret per block = best task's true value - chosen task's true value.

    python research/benchmark.py           writes research/benchmarks/
    python research/benchmark.py --replot  redraws the figure and tables from the saved sessions
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "autoNeuro"))

from agent.agent import Agent, make_agent  # noqa: E402
from core.experiment import DiscreteSpace  # noqa: E402

PAPER_SPACE = HERE / "recorded_runs" / "paper_space.json"
PAPER_BURN_IN = ["high_opac_checker", "rest", "slow_tap", "fast_tap", "low_opac_checker"]

# Medians over the eight February runs: SD of one task's block values, and the spread of task means.
RECORDED_NOISE_SD = 1.5
RECORDED_SPREAD = 3.0


# ---------------------------------------------------------------- recorded runs

def list_recorded_runs(root) -> list[Path]:
    return sorted(p for p in Path(root).glob("*/results_*") if p.is_dir())


class RecordedRun:
    """One results folder from the scanner."""

    def __init__(self, path, space: DiscreteSpace | None = None):
        self.path = Path(path)
        self.space = space or DiscreteSpace.from_summary(PAPER_SPACE)
        self.visited_coords = np.array(self._pickle("visited_coords"), dtype=float)
        self.visited_metrics = np.array(self._pickle("visited_metrics"), dtype=float).reshape(-1)
        self.block_ids = np.array(self._pickle("block_ids"))
        self.task_names = list(self._pickle("task_names"))
        self.task_sequence = self._task_sequence()
        self.decisions = self._load_decisions()
        self.n_blocks_with_metric = len(self.visited_metrics)
        self.metric_sign = self._infer_sign()
        self.notes = self._notes()

    def __repr__(self):
        return f"RecordedRun({self.path.name}: {self.notes})"

    def _pickle(self, name):
        with open(self.path / f"{name}_data.pkl", "rb") as f:
            return pickle.load(f)

    def z_values(self, B: int) -> np.ndarray:
        """(B, 2) z of the two regions as the GLM gave them after block B."""
        with open(self.path / "glm_debug" / f"z_values_block{B}.json") as f:
            return np.array(json.load(f), dtype=float)

    def metrics_at_block(self, B: int) -> np.ndarray:
        """The metric for blocks 1..B as the agent saw it after block B."""
        z = self.z_values(B)
        return self.metric_sign * (z[:, 0] - z[:, 1])

    def values_by_task(self) -> dict[int, np.ndarray]:
        """Final metric values grouped by task (row number in the space)."""
        tasks = self.task_sequence[: self.n_blocks_with_metric]
        out = {i: [] for i in range(len(self.space))}
        for task, value in zip(tasks, self.visited_metrics):
            out[self.space.index_of(task)].append(float(value))
        return {i: np.array(v, dtype=float) for i, v in out.items()}

    def _task_sequence(self):
        seq, last = [], None
        for t, b in zip(self.task_names, self.block_ids):
            if b > 0 and b != last:
                seq.append(t)
                last = b
        return seq

    def _load_decisions(self):
        out = {}
        for f in (self.path / "agent_decision_debug").glob("agent_decision_block*.json"):
            m = re.search(r"block(\d+)\.json$", f.name)
            if m:
                with open(f) as fh:
                    out[int(m.group(1))] = json.load(fh)
        return dict(sorted(out.items()))

    def _infer_sign(self):
        # some runs maximised z(a) - z(b), others z(b) - z(a)
        B = self.n_blocks_with_metric
        if B == 0:
            return 1
        z = self.z_values(B)
        plus = np.max(np.abs(self.visited_metrics - (z[:, 0] - z[:, 1])))
        minus = np.max(np.abs(self.visited_metrics - (z[:, 1] - z[:, 0])))
        return 1 if plus <= minus else -1

    def _notes(self):
        if not self.decisions:
            return "no agent decisions recorded"
        first, last = min(self.decisions), max(self.decisions)
        k_first = self.decisions[first]["acquisition"]["kappa"]
        k_last = self.decisions[last]["acquisition"]["kappa"]
        return (f"burn-in {first} blocks; {len(self.task_sequence)} task blocks; metric sign {self.metric_sign:+d}; "
                f"recorded kappa {k_first:.2f} -> {k_last:.2f} "
                f"(paper schedule {50.0 / np.log(first + 1):.2f} -> {50.0 / np.log(last + 1):.2f})")


# ---------------------------------------------------------------- where block values come from

class Replay:
    """A chosen task gets one of the values it gave in a recorded run, drawn at random."""
    family = "replay"

    def __init__(self, run: RecordedRun):
        self.name = run.path.name
        self.values = run.values_by_task()
        self.n_tasks = len(run.space)
        never = [t for t, v in self.values.items() if len(v) == 0]
        if never:
            raise ValueError(f"{self.name}: tasks never shown: {never}")
        self.true_means = np.array([self.values[t].mean() for t in range(self.n_tasks)])
        self.noise_sd = float(np.sqrt(2.0))   # standard error of z(a) - z(b)

    def draw(self, task, rng) -> float:
        return float(rng.choice(self.values[int(task)]))


class Synthetic:
    """A known value per task plus Gaussian noise."""
    family = "synthetic"

    def __init__(self, space: DiscreteSpace, means, noise_sd: float, name: str):
        self.true_means = np.asarray(means, dtype=float)
        if len(self.true_means) != len(space):
            raise ValueError("one mean per task required")
        self.noise_sd = float(noise_sd)
        self.name = name
        self.n_tasks = len(space)

    def draw(self, task, rng) -> float:
        return float(self.true_means[int(task)] + rng.normal(0.0, self.noise_sd))


def february_replays(root=HERE / "recorded_runs") -> list[Replay]:
    runs = [p for p in list_recorded_runs(root) if "2026-02" in str(p)]
    return [Replay(RecordedRun(p)) for p in sorted(runs)]


def synthetic_curves(space: DiscreteSpace, noise_sd=RECORDED_NOISE_SD, spread=RECORDED_SPREAD) -> list[Synthetic]:
    """Along the first axis: a peak at the 4th task, a ramp, and flat."""
    x = space.coordinates[:, 0]
    peak_at = x[min(3, len(x) - 1)]
    width = max(space.nearest_neighbour_distance(), 1e-6)
    bump = np.exp(-0.5 * ((x - peak_at) / width) ** 2)
    peaked = (bump - bump.min()) / (bump.max() - bump.min()) * spread
    ramp = (x - x.min()) / (x.max() - x.min()) * spread if x.max() > x.min() else np.zeros_like(x)
    return [Synthetic(space, peaked, noise_sd, "peaked"),
            Synthetic(space, ramp, noise_sd, "ramp"),
            Synthetic(space, np.zeros_like(x), noise_sd, "flat")]


# ---------------------------------------------------------------- one session

COLUMNS = ["agent", "env", "env_family", "seed", "block", "arm", "reward", "regret", "cum_regret", "decision_seconds"]


def simulate_session(agent: Agent, source, space: DiscreteSpace, n_blocks: int, burn_in: list[str], seed: int,
                     label: str | None = None, capture_state: bool = False) -> pd.DataFrame:
    """One row per block: the task chosen (arm), the value drawn (reward), regret, and decision time.

    capture_state=True additionally records the agent's state (agent.state()) after
    every agent-driven decision (None for burn-in blocks) in a 'state' column — the
    replay player's per-block posterior. Zero behaviour change when off: the other
    columns are computed identically either way.
    """
    rng = np.random.default_rng(seed)
    agent.reset(space, np.random.default_rng(seed + 1_000_003))
    best = float(np.max(source.true_means))
    tasks, values, regret, secs, states = [], [], [], [], []
    for b in range(n_blocks):
        t0 = time.perf_counter()
        state = None
        if b < len(burn_in):
            task = space.index_of(burn_in[b])
        else:
            agent.update(tasks, values, noise=[source.noise_sd] * len(values))
            task = int(agent.propose())
            if capture_state:
                state = agent.state()
        secs.append(time.perf_counter() - t0 if b >= len(burn_in) else 0.0)
        tasks.append(task)
        values.append(source.draw(task, rng))
        regret.append(best - float(source.true_means[task]))
        states.append(state)
    frame = {"agent": label or agent.name, "env": source.name, "env_family": source.family, "seed": seed,
             "block": np.arange(n_blocks), "arm": tasks, "reward": values, "regret": regret,
             "cum_regret": np.cumsum(regret), "decision_seconds": secs}
    columns = list(COLUMNS)
    if capture_state:
        frame["state"] = states
        columns = columns + ["state"]
    return pd.DataFrame(frame, columns=columns)


# ---------------------------------------------------------------- the benchmark

class BalancedShuffleAgent(Agent):
    """The conventional design: each task once per cycle, in a new random order each cycle."""
    name = "balanced_shuffle"
    summary = "each task equally often, random order; no learning"

    def propose(self) -> int:
        self._require_reset()
        counts = np.bincount(self.indices, minlength=len(self.space))
        least = np.flatnonzero(counts == counts.min())
        return int(self.rng.choice(least))


def build_agent(name: str, **params) -> Agent:
    return BalancedShuffleAgent(**params) if name == "balanced_shuffle" else make_agent(name, **params)


# label in the tables: (agent name, settings)
AGENTS_COMPARED = {
    "fixed_sequence": ("fixed_sequence", {}),
    "random": ("random", {}),
    "balanced_shuffle": ("balanced_shuffle", {}),
    "gp_ucb": ("gp", {"acquisition": "ucb"}),
    "gp_ei": ("gp", {"acquisition": "ei"}),
    "bandit_ucb1": ("bandit", {"policy": "ucb1"}),
    "bandit_thompson": ("bandit", {"policy": "thompson"}),
    "gp_ucb_tuned": ("gp", {"acquisition": "ucb", "noise": "given", "len_scale_bounds": "auto"}),
    "gp_ei_tuned": ("gp", {"acquisition": "ei", "noise": "given", "len_scale_bounds": "auto"}),
}

# colour, line, marker per agent in the figure
STYLE = {
    "fixed_sequence": ("#2a78d6", "-", "o"), "random": ("#eb6834", "--", "s"), "gp_ucb": ("#1baf7a", "-", "^"),
    "gp_ei": ("#eda100", "-.", "D"), "bandit_ucb1": ("#e87ba4", ":", "v"), "bandit_thompson": ("#008300", "--", "P"),
    "gp_ucb_tuned": ("#6250d6", "-", "X"), "gp_ei_tuned": ("#e34948", "-.", "*"), "balanced_shuffle": ("#555555", ":", "h"),
}


def run_benchmark(agents: dict, sources: list, space: DiscreteSpace, n_blocks: int, burn_in: list[str],
                  seeds) -> pd.DataFrame:
    sessions = [simulate_session(build_agent(name, **params), src, space, n_blocks, burn_in, seed, label=label)
                for src in sources for label, (name, params) in agents.items() for seed in seeds]
    return pd.concat(sessions, ignore_index=True)


def regret_table(df: pd.DataFrame, after: int) -> pd.DataFrame:
    """Per agent: final cumulative regret, share of blocks after burn-in on the best task, decision time."""
    last = df.loc[df.groupby(["agent", "env", "seed"]).block.idxmax()]
    final = last.groupby(["agent", "env_family"]).cum_regret.agg(["mean", "std", "count"]).reset_index()
    final.columns = ["agent", "env_family", "final_cum_regret_mean", "final_cum_regret_sd", "n_episodes"]
    final["final_cum_regret_sd"] = final["final_cum_regret_sd"].fillna(0.0)
    tail = df[df.block >= after]
    on_best = tail.assign(on_best=tail.regret == 0).groupby(["agent", "env_family"]).on_best.mean()
    ms = tail.groupby(["agent", "env_family"]).decision_seconds.median().mul(1000)
    out = (final.merge(on_best.rename("frac_on_best_mean").reset_index(), on=["agent", "env_family"])
                .merge(ms.rename("decision_ms_median").reset_index(), on=["agent", "env_family"]))
    return (out[["agent", "env_family", "n_episodes", "final_cum_regret_mean", "final_cum_regret_sd",
                 "frac_on_best_mean", "decision_ms_median"]]
            .sort_values(["env_family", "final_cum_regret_mean"]).reset_index(drop=True))


def blocks_to_converge(tasks, values, true_means, start: int) -> float:
    """The block from which the running mean per task names the true best task at every later block."""
    best = int(np.argmax(true_means))
    sums = np.zeros(len(true_means))
    counts = np.zeros(len(true_means))
    right = []
    for t, v in zip(tasks, values):
        sums[t] += v
        counts[t] += 1
        est = np.where(counts > 0, sums / np.maximum(counts, 1), -np.inf)
        right.append(int(np.argmax(est)) == best)
    right = np.array(right)
    for b in range(max(start - 1, 0), len(right)):
        if right[b:].all():
            return float(b + 1)
    return float("nan")


def mapping_table(df: pd.DataFrame, true_means: dict, after: int) -> pd.DataFrame:
    """How well each design measures every task (R2.5).

    Each task's estimate is the plain mean of the blocks collected for it. Per task, across seeds: bias, SD
    and their combination (RMSE), then averaged over tasks; also the error on the best task alone, the
    least-sampled task's block count, and blocks until the best task is named for good (flat curves skipped).
    """
    sessions, estimates = [], []
    for (agent, env, fam, seed), g in df.sort_values("block").groupby(["agent", "env", "env_family", "seed"]):
        truth = np.asarray(true_means[env], dtype=float)
        tasks, values = g.arm.to_numpy(int), g.reward.to_numpy(float)
        counts = np.bincount(tasks, minlength=len(truth))
        est = np.bincount(tasks, weights=values, minlength=len(truth)) / np.maximum(counts, 1)
        tied = np.sum(np.isclose(truth, truth.max())) > 1
        sessions.append((agent, env, fam, seed, int(counts.min()),
                         np.nan if tied else blocks_to_converge(tasks, values, truth, after), tied))
        for t in range(len(truth)):
            estimates.append((agent, env, fam, seed, t, est[t], truth[t], t == int(np.argmax(truth)) and not tied))
    ses = pd.DataFrame(sessions, columns=["agent", "env", "env_family", "seed", "min_blocks", "converge", "tied"])
    est = pd.DataFrame(estimates, columns=["agent", "env", "env_family", "seed", "task", "est", "truth", "is_best"])
    est["err"] = est.est - est.truth
    per_task = (est.groupby(["agent", "env", "env_family", "task"])
                   .agg(bias=("err", "mean"), sd=("est", "std"), mse=("err", lambda e: np.mean(e ** 2)),
                        is_best=("is_best", "first")).reset_index())
    out = (per_task.groupby(["agent", "env_family"])
                   .agg(rmse=("mse", lambda m: float(np.sqrt(np.mean(m)))),
                        mean_abs_bias=("bias", lambda b: float(np.mean(np.abs(b)))),
                        mean_sd=("sd", "mean")).reset_index())
    best = (per_task[per_task.is_best].groupby(["agent", "env_family"]).mse
            .agg(lambda m: float(np.sqrt(np.mean(m)))).rename("best_task_rmse").reset_index())
    least = ses.groupby(["agent", "env_family"]).agg(min_blocks_per_task=("min_blocks", "mean")).reset_index()
    conv = (ses[~ses.tied].groupby(["agent", "env_family"])
               .agg(frac_converged=("converge", lambda c: float(np.mean(~np.isnan(c)))),
                    median_blocks_to_converge=("converge",
                                               lambda c: float(np.nanmedian(c)) if (~np.isnan(c)).any() else np.nan))
               .reset_index())
    out = (out.merge(best, on=["agent", "env_family"], how="left")
              .merge(least, on=["agent", "env_family"])
              .merge(conv, on=["agent", "env_family"], how="left"))
    return out.sort_values(["env_family", "rmse"]).reset_index(drop=True)


def plot_regret(df: pd.DataFrame, out_path) -> Path:
    """Mean cumulative regret per block, one line per agent, replay and synthetic side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    text, grid, bg = "#333333", "#dddddd", "#fcfcfb"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    families = [f for f in ("replay", "synthetic") if f in set(df.env_family)]
    fig, axes = plt.subplots(1, len(families), figsize=(6.5 * len(families), 4.4), squeeze=False, facecolor=bg)
    for ax, fam in zip(axes[0], families):
        sub = df[df.env_family == fam]
        ax.set_facecolor(bg)
        ends = {}
        for name in [a for a in AGENTS_COMPARED if a in set(sub.agent)]:
            colour, line, marker = STYLE[name]
            m = sub[sub.agent == name].groupby("block").cum_regret.mean()
            ax.plot(m.index, m.values, color=colour, ls=line, marker=marker, markevery=5, ms=6, lw=2, label=name)
            ends[name] = (m.index[-1], m.values[-1])
        # names at the line ends, nudged apart so they do not overlap
        gap = 0.045 * (max(v for _, v in ends.values()) or 1.0)
        placed = []
        for name, (x_end, y_end) in sorted(ends.items(), key=lambda kv: kv[1][1]):
            y = y_end if not placed else max(y_end, placed[-1] + gap)
            placed.append(y)
            ax.annotate(name, (x_end, y_end), xytext=(x_end * 1.02, y), textcoords="data", va="center",
                        fontsize=8, color=text,
                        arrowprops=dict(arrowstyle="-", color=grid, lw=0.8) if abs(y - y_end) > 1e-9 else None)
        n_env, n_seed = sub.env.nunique(), sub.seed.nunique()
        ax.set_title(f"{fam}: {n_env} environment{'s' if n_env != 1 else ''} x {n_seed} seed{'s' if n_seed != 1 else ''}",
                     color=text, fontsize=11)
        ax.set_xlabel("block", color=text)
        ax.set_ylabel("mean cumulative regret", color=text)
        ax.grid(True, color=grid, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=text)
        burn = (sub.decision_seconds == 0).groupby(sub.block).all()
        if burn.any():
            ax.axvspan(-0.5, burn[burn].index.max() + 0.5, color=grid, alpha=0.5, lw=0, label="burn-in")
        ax.legend(frameon=False, fontsize=8, labelcolor=text, loc="upper left")
        ax.set_xlim(right=sub.block.max() * 1.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=bg)
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true", help="redraw from an existing episodes.csv.gz")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--blocks-replay", type=int, default=28, help="the February runs had 22 to 28 blocks")
    ap.add_argument("--blocks-synthetic", type=int, default=50)
    ap.add_argument("--out-dir", default=str(HERE / "benchmarks"))
    args = ap.parse_args()

    space = DiscreteSpace.from_summary(PAPER_SPACE)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    replays, synthetic = february_replays(), synthetic_curves(space)
    true_means = {s.name: s.true_means for s in replays + synthetic}

    if args.replot:
        df = pd.read_csv(out / "episodes.csv.gz")
    else:
        from sklearn.exceptions import ConvergenceWarning
        warnings.filterwarnings("ignore", category=ConvergenceWarning)   # the paper's GP often sits at its bounds
        seeds = range(args.seeds)
        df = pd.concat([run_benchmark(AGENTS_COMPARED, replays, space, args.blocks_replay, PAPER_BURN_IN, seeds),
                        run_benchmark(AGENTS_COMPARED, synthetic, space, args.blocks_synthetic, PAPER_BURN_IN, seeds)],
                       ignore_index=True)
        df.to_csv(out / "episodes.csv.gz", index=False)

    regret = regret_table(df, after=len(PAPER_BURN_IN))
    mapping = mapping_table(df, true_means, after=len(PAPER_BURN_IN))
    regret.to_csv(out / "summary.csv", index=False)
    mapping.to_csv(out / "mapping.csv", index=False)
    plot_regret(df, out / "regret.png")
    pd.set_option("display.width", 160)
    print("Finding the best task (regret):")
    print(regret.round(3).to_string(index=False))
    print("\nMeasuring every task (R2.5):")
    print(mapping.round(3).to_string(index=False))
    print(f"\nwrote summary.csv, mapping.csv, regret.png, episodes.csv.gz to {out}")


if __name__ == "__main__":
    main()
