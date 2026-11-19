"""R2.7: the same synthetic surfaces (a peak at x=0.5 of width 0.5, and a ramp; spread 3, noise SD 1.5) sampled on
spaces of 5, 10, 20 and 40 tasks. How do blocks to converge and regret grow with the number of tasks?"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]; sys.path.insert(0, str(D / "research"))
import benchmark as O
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
out = D / "research" / "benchmarks" / "2026-11-06"
agents = {"balanced_shuffle": ("balanced_shuffle", {}), "gp_ucb": ("gp", {"acquisition": "ucb"}),
          "gp_ei": ("gp", {"acquisition": "ei"}), "bandit_thompson": ("bandit", {"policy": "thompson"})}
N_BLOCKS, SEEDS = 80, range(5)
frames, truth = [], {}
for N in (5, 10, 20, 40):
    x = np.linspace(-1, 1, N)
    space = O.DiscreteSpace.from_dict({"dimensions": ["dimension_1"],
        "tasks": [{"task_id": f"t{k:02d}", "variant_id": f"t{k:02d}_v1", "dimension_values": {"dimension_1": float(v)}} for k, v in enumerate(x)]})
    bump = np.exp(-0.5 * ((x - 0.5) / 0.5) ** 2); peaked = (bump - bump.min()) / (bump.max() - bump.min()) * O.RECORDED_SPREAD
    ramp = (x - x.min()) / (x.max() - x.min()) * O.RECORDED_SPREAD
    envs = [O.Synthetic(space, peaked, O.RECORDED_NOISE_SD, f"peaked_N{N}"),
            O.Synthetic(space, ramp, O.RECORDED_NOISE_SD, f"ramp_N{N}")]
    burn_in = [space.task_ids[i] for i in np.linspace(0, N - 1, 5).round().astype(int)]
    df = O.run_benchmark(agents, envs, space, N_BLOCKS, burn_in, SEEDS)
    df["n_tasks"] = N; frames.append(df)
    truth.update({e.name: e.true_means for e in envs})
    print("done N =", N, flush=True)
df = pd.concat(frames, ignore_index=True); df.to_csv(out / "space_size_episodes.csv.gz", index=False)
res = []
for N, g in df.groupby("n_tasks"):
    s = O.regret_table(g, after=5); m = O.mapping_table(g, truth, after=5)
    r = s.merge(m[["agent", "env_family", "rmse", "frac_converged", "median_blocks_to_converge"]], on=["agent", "env_family"]); r["n_tasks"] = N
    res.append(r)
res = pd.concat(res, ignore_index=True)[["n_tasks", "agent", "final_cum_regret_mean", "frac_on_best_mean", "rmse", "frac_converged", "median_blocks_to_converge"]]
res.to_csv(out / "space_size_summary.csv", index=False)
pd.set_option("display.width", 200); print(res.round(3).to_string(index=False)); print("wrote", out / "space_size_summary.csv")
