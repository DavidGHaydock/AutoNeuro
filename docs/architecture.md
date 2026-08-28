# AutoNeuro — architecture

## The closed loop

    scanner → acquisition (volume source) → preprocessing → metric module → search module → presentation → scanner
                    ↑                                                                           │
                    └─────────────────────── next task (block) ←───────────────────────────────┘

One loop stage per process concern: **acquisition** (volumes arrive), **preprocessing** (per-volume
realignment, masking), **metric module** (one scalar per block), **search module** (chooses the next
task), **presentation** (shows the task). The loop is unchanged regardless of which modules are
plugged in.

## The four seams (config-driven registries)

Every seam implements a small interface and is selected by one config key, so modules can be added,
removed, or swapped without touching the rest of the pipeline.

| Seam | Interface | Registry / config key | Code |
|---|---|---|---|
| **Search module** — selects the next task | `SearchStrategy` (surrogate + selection policy) + `SelectionPolicy` + `SurrogateBackend` + `StoppingRule` | `search_strategy` + `strategy_kwargs`, `stopping_rule` | `autoNeuro/search/` |
| **Metric module** — one value per block | `Metric.compute(data, design_matrix, meta) -> (value, uncertainty, aux)` | `target_metric` + `metric_kwargs` | `autoNeuro/processing/metrics/` |
| **Task space** — the coordinate system of tasks | `TaskSpace.points`, `task_ids`, `coord_of/to_coord`, `kernel` | `task_space_type` + `task_space_kwargs` | `autoNeuro/core/task_space.py` |
| **Volume source** — where volumes come from | `VolumeSource` yields `(volume, meta)` per TR | `volume_source` + `volume_source_kwargs` | `autoNeuro/processing/volume_sources/` |

Supporting seams: **task-source adapters** (`task_source`: generated / BIDS events / task batteries /
Cognitive Atlas) and **decision records** (`autoNeuro/utils/saving.py`, schema stable across backends).

## What the search module does per block

1. `SearchModule.select_next_task(X, y, task_space, burn_in=False, save_path=None)`:
   - burn-in: uniform over unvisited tasks (until the experimenter's seed list is exhausted);
   - otherwise: fit the strategy's surrogate on the history `(X, y)`, score all candidate tasks with
     the selection policy, return the argmax (randomised among ties);
   - if `save_path` is given, append a decision record.
2. `SearchModule.should_stop(X, y, task_space)`: consults the configured stopping rule
   (`none` | `stable_argmax` | `posterior_variance`).

Strategies implemented: `gp_ucb` (sklearn GP, Matern-5/2 + White kernel, kappa schedules log/static/
linear, selection policies ucb/ei/thompson/bald), `optuna_tpe`, `optuna_nsga2` (multi-objective),
`random`, `balanced`; BoTorch backends (`SingleTaskGP`, `FixedNoiseGP` heteroscedastic,
`MultiTaskGP` cross-subject stub) and the `CNPBackend` (meta-training required — see roadmap).
`legacy.py` is the verbatim reference implementation of the online search module's GP-UCB math, used
only by the conformance test.

## Latency envelope (why the seams work in real time)

Measured on the demonstration runs (TR = 1 s): volume cadence ~1.0 s; preprocessing ~129 ms;
GLM ~6 ms; selection ~20 ms; arrival→selection ≈ 130–160 ms, comfortably inside the TR.
The search module only ever sees one scalar per block, so any surrogate that fits in
milliseconds on ≤ ~50 observations is a valid drop-in.
