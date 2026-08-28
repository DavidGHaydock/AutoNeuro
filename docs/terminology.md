# AutoNeuro — canonical terminology

One concept, one name. This table is the source of truth for the codebase and the paper.
Terms marked *were* are retired; do not reintroduce them.

| Term | Definition | *Was called* | Notes |
|---|---|---|---|
| **search module** | The component that selects the next task. It owns one **strategy** (a **surrogate model** + a **selection policy**) and a **stopping rule**, and writes **decision records**. | *agent* | Code: `autoNeuro/search/search_module.py` (class `SearchModule`). The paper's "Bayesian optimiser" is the search module's default strategy. |
| **strategy** | One (surrogate model + selection policy) combination. Registry entries: `gp_ucb`, `gp_temporal`, `gp_fixednoise`, `lucb`, `successive_elimination`, `safe`, `optuna_tpe`, `optuna_nsga2`, `random`, `balanced`. | *search strategy*, *search algorithm*, *agent* | Config key: `search_strategy`. Code: `autoNeuro/search/strategies/`. |
| **surrogate model** | The model of the metric over the task space (GP backends, TPE, BoTorch, CNP). | *GP model*, *the model*, *backend* | Interface: `SurrogateBackend` (fit / posterior / state). |
| **selection policy** | The function that scores candidate tasks from the surrogate posterior (UCB, EI, Thompson, BALD). | *acquisition policy*, *acquisition function* | Renamed to remove the clash with **acquisition** (scanner data). Interface: `SelectionPolicy`. |
| **stopping rule** | Decides when the run has converged (`stable_argmax`, `posterior_variance`, `posterior_argmax`). | — | Code: `autoNeuro/search/stopping.py`. |
| **task space** | The bounded coordinate system of tasks. `discrete` / `continuous` / `embedded`. | *experiment space*, *experimental space* | Code: `autoNeuro/core/task_space.py`. |
| **task** | A point in the task space; the thing presented to the participant. | *condition*, *task condition* | One block samples one task. |
| **metric module** | Computes the per-block brain metric (GLM contrast, decoding, RSA, behavioural…). | *brain metric* | Config key: `target_metric`. Code: `autoNeuro/processing/metrics/`. |
| **volume source** | The acquisition seam: offline NIfTI replay (`offline`), nitorch lazy replay (`nitorch`), directory watcher, BIDS replay, Gadgetron ISMRMRD streaming (`gadgetron`). | — | Config key: `volume_source`. Code: `autoNeuro/processing/volume_sources/`. |
| **acquisition** | The loop stage where volumes arrive from the scanner. | — | Do **not** use for BO scoring; that is the **selection policy**. |
| **block** | The sampling unit: one block → one metric observation. | — | — |
| **burn-in** | Initial phase of experimenter-chosen tasks before the search module takes over. | — | Config: `initial_samples_path`. |
| **decision record** | Backend-agnostic JSON written per selection. | — | Code: `autoNeuro/utils/saving.py`. Schema is stable; backend internals stay nested under `backend`. |
| **registry** | A config-keyed module registry; every seam has one. Adding a module = implement the interface + register + select via config. | — | See `docs/module-guide.md`. |

## Retired terms (do not use)

- **agent** / **optimisation agent** → **search module**
- **acquisition policy** / **acquisition function** (BO sense) → **selection policy**
- **experiment space** → **task space**
- **condition** (as a task-space point) → **task**
- **search algorithm** → **search strategy**
- **GP model** / **the model** (when referring to the surrogate) → **surrogate model**
