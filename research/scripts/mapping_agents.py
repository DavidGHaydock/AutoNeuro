"""Same benchmark as research/offline.py, for the two mapping acquisition rules only (variance, ivr)."""
import sys, warnings
from pathlib import Path
import pandas as pd
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]; sys.path.insert(0, str(D / "research"))
import benchmark as O
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
out = D / "research" / "benchmarks" / "2026-11-06"
space = O.DiscreteSpace.from_summary(O.PAPER_SPACE)
replay_envs = O.february_replays(); synth_envs = O.synthetic_curves(space)
true_means = {e.name: e.true_means for e in replay_envs + synth_envs}
agents = {"gp_variance": ("gp", {"acquisition": "variance"}), "gp_ivr": ("gp", {"acquisition": "ivr"})}
df = pd.concat([O.run_benchmark(agents, replay_envs, space, 28, O.PAPER_BURN_IN, range(10)),
                O.run_benchmark(agents, synth_envs, space, 50, O.PAPER_BURN_IN, range(10))], ignore_index=True)
df.to_csv(out / "mapping_agents_episodes.csv.gz", index=False)
O.regret_table(df, after=len(O.PAPER_BURN_IN)).to_csv(out / "mapping_agents_summary.csv", index=False)
O.mapping_table(df, true_means, after=len(O.PAPER_BURN_IN)).to_csv(out / "mapping_agents_mapping.csv", index=False)
print("done")
