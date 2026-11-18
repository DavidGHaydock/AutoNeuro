# AutoNeuro — module guide (add / remove modules)

Every module lives behind a registry. Adding one is always the same four steps:
**implement the interface → register it → select it via config → test it**.
Removing one is: **unregister it (and remove its config default if it is the default)**.

## Add a search strategy (surrogate + selection policy)

1. Implement in `autoNeuro/search/strategies/` (e.g. `my_strategy.py`):

   ```python
   from .base import SearchStrategy, SurrogateBackend, Posterior

   class MyBackend(SurrogateBackend):
       def fit(self, X, y, y_var=None): ...
       def posterior(self, X_cand) -> Posterior: ...
       def state(self) -> dict: ...

   class MyStrategy(SearchStrategy):
       name = "my_strategy"
       def __init__(self, **kwargs):
           super().__init__(backend=MyBackend(), selection_policy=SomePolicy(), name="my_strategy")
   ```

2. Register in `search/strategies/__init__.py`: add to `STRATEGY_REGISTRY` (and `__all__`).

Delivered registry entries (current): strategies `gp_ucb` (policies ucb/ei/thompson/bald/kg/mes), `gp_temporal`, `gp_fixednoise`, `portfolio`, `lucb`, `successive_elimination`, `safe`, `optuna_tpe`, `optuna_nsga2`, `random`, `balanced`; metrics `two_regions_glm_diff`, `two_regions_glm_kalman` (A2.4), `glm_contrast`, `decoding_accuracy`, `rsa_dissimilarity`, `behavioral_accuracy`; stream tooling `search/drift.py` (B4), `search/robust.py` (A2.3 veto), `search/cross_subject.py` (B6).
3. Select via config: `Config(search_strategy="my_strategy", strategy_kwargs={...})`.
4. Add a test in `tests/test_strategies.py` (mirror `test_gp_ucb_finds_optimum`).

To use a new **selection policy** only: implement `SelectionPolicy.score(posterior, step, y_best, y)`
in `search/strategies/policies.py` and pass `selection_policy="my_policy"` to `GPUCBStrategy`
(via `strategy_kwargs`). To use a new **surrogate backend** only: implement `SurrogateBackend`
and wrap it in a strategy, or swap it into an existing strategy's constructor.

## Add a stopping rule

1. Implement in `autoNeuro/search/stopping.py` (e.g. `class MyRule: def should_stop(self, history)`).
2. Register in `get_stopping_rule(name, **kwargs)`.
3. Select: `Config(stopping_rule="my_rule", stopping_kwargs={...})`.

## Add a metric module

1. Implement in `autoNeuro/processing/metrics/`:

   ```python
   from . import Metric   # registry base

   class MyMetric(Metric):
       name = "my_metric"
       def compute(self, data, design_matrix, meta=None):
           ...
           return value, uncertainty_or_None, aux_dict
   ```

2. Register in `processing/metrics/__init__.py` (`METRIC_REGISTRY`).
3. Select: `Config(target_metric="my_metric", metric_kwargs={...})`.

## Add a task space

1. Subclass `TaskSpace` in `autoNeuro/core/task_space.py` (discrete / continuous / embedded exist).
2. Wire into `task_space_type` selection (config) — see `core/config.py` and `run_loop.py`.

## Add a volume source

1. Implement the `VolumeSource` protocol in `autoNeuro/processing/volume_sources/`
   (yield `(volume, meta)` per TR; `offline` / `directory_watcher` / `bids_replay` /
   `nitorch` / `gadgetron` exist).
2. Register in `VOLUME_SOURCE_REGISTRY` in `processing/volume_sources/__init__.py`.
3. Select: `Config(volume_source="my_source", volume_source_kwargs={...})`.

The `gadgetron` source (online ISMRMRD streaming) has its own integration and
verification process: see `docs/gadgetron-integration.md` and
`scripts/verify_gadgetron.py`.

## Removing a module

Delete its registration (registry dict / `get_*` dispatcher) and, if it was the default, update the
config default. Tests that reference it must go too. The loop, the decision-record schema, and the
other registries are untouched — that is the point of the seams.

## Guarantees

- **Conformance**: the refactored `gp_ucb` reproduces the legacy online implementation's decisions
  (`tests/test_strategies.py::test_conformance_legacy_vs_refactor`).
- **Reproducibility**: all strategies accept explicit seeds; fitted kernel parameters, selection
  values, and posterior statistics are recorded per decision.
- **Stable records**: swapping a surrogate or selection policy never changes the decision-record
  schema (`tests/test_saving.py`).

## Running the tests

    python -m pytest tests/ -q      # 77 passed, 2 skipped (BoTorch backend without torch;
                                    # nitorch source without nitorch)

Environment: `envs/autoneuro-venv` in the sandbox root (sklearn, optuna, nibabel).
