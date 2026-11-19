# Benchmark outputs

From `python research/benchmark.py`. `regret.png` and `summary.csv` compare the agents on the eight
February runs replayed block by block (28 blocks, 10 seeds) and on three synthetic surfaces.
Regret counts blocks spent off the best task. `ablation_step4/` changes one GP setting at a time.
`2026-11-06/` holds the mapping benchmark, the space-size runs and the AR(1) refits.

Replay serves the recorded metric values, so it uses the paper's GLM as it ran.
