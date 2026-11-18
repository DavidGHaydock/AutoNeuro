# AutoNeuro — modular extension package

This is the canonical AutoNeuro codebase: the modular layer for real-time, closed-loop
(neuroadaptive) fMRI. It implements the pluggable components described in the AutoNeuro manuscript:
interchangeable **search modules** (surrogate model + selection policy), **metric modules**,
**task spaces**, and **volume sources**, together with the supporting tests.

**Repository & release:** private, mirrored on GitHub (`autoneuro-codebase`) and GitLab. The
reviewed, manuscript-described implementation is the annotated tag **`paper-state`** — that tag
is the version the paper reports. The research record (experiments, reviews, manuscript) lives in
the companion repository `autoneuro-research`. Test suite: **91 passed / 2 skipped** (the skips
are the optional-dependency tests — BoTorch and nitorch; as of 2026-09-03).

Terminology is canonicalised — see `docs/terminology.md` before naming anything.

## Package layout

    autoNeuro/
      core/
        config.py           # configuration dataclass for all seams
        task_space.py       # TaskSpace: discrete / continuous / embedding-based
        task_adapters.py    # task-source adapters (BIDS events, task batteries, Cognitive Atlas)
      search/
        search_module.py    # SearchModule: strategy + stopping rule orchestration
        legacy.py           # verbatim reference implementation of the online search module (conformance)
        stopping.py         # stopping rules
        calibration.py      # per-decision calibration review
        audit.py            # session-end audit report
        strategies/         # strategies (surrogate + selection policy) + policy + surrogate backends
      processing/
        metrics/            # metric registry (GLM contrasts, decoding, RSA, behavioural)
        qc.py               # per-volume QC (DVARS / framewise displacement / block verdicts)
        volume_sources/     # volume sources: online Gadgetron, offline NIfTI replay,
                            # directory-watcher, BIDS replay, optional nitorch lazy loader
      utils/
        saving.py           # backend-agnostic decision records
    scripts/                # verify_gadgetron.py, pipe simulator, dashboard (M1)
    extensions/             # optional extension plugins (own feat/* branches):
                            #   autoneuro-dashboard  — live experimenter dashboard (consumer-only)
                            #   autoneuro-psychopy    — PsychoPy presentation backend (plan/pipe contract)
    tests/                  # pytest suite
    docs/                   # terminology, architecture, module guide, roadmap, plugin specs

## Key interfaces

- **SearchStrategy** (`search/strategies`): surrogate + selection policy used to select the next
  task-space point. Implemented: GP-UCB (default), temporal GP (`gp_temporal`), fixed-noise GP
  (`gp_fixednoise`, per-observation noise via `y_var`), LUCB and successive elimination
  (empirical bandits), safety-constrained wrapper (`safe`), random, balanced, Optuna TPE,
  Optuna NSGA-II (multi-objective). Surrogate backends: scikit-learn GP, fixed-noise GP
  (heteroscedastic), BoTorch single-task GP (optional), multi-task GP (stub), conditional
  neural process (stub).
- **SelectionPolicy** (`search/strategies/policies.py`): UCB, expected improvement, Thompson
  sampling, information-gain (BALD), knowledge gradient (KG, one-step lookahead) and
  max-value entropy search (MES). (Not
  "acquisition" — that term is reserved for scanner data.)
- **StoppingRule** (`search/stopping.py`): `stable_argmax`, `posterior_variance`,
  `posterior_argmax` (fixed-confidence best-task identification).
- **Metric** (`processing/metrics`): per-block brain metrics — two-region GLM difference (default;
  direction configurable), generic region-weighted GLM contrast, decoding accuracy, representational
  dissimilarity, behavioural accuracy.
- **TaskSpace** (`core/task_space.py`): discrete grids, continuous bounded spaces, embeddings of
  high-dimensional task features (PCA/MDS).
- **VolumeSource** (`processing/volume_sources`): the site-agnostic acquisition seam — online
  Gadgetron (external-module topology, header-ordered slice assembly), offline NIfTI replay,
  directory-watcher polling, BIDS/OpenNeuro replay at the scan TR, and the optional lazy nitorch
  loader.

## Usage

    from autoNeuro.core.config import Config
    from autoNeuro.core.task_space import DiscreteTaskSpace
    from autoNeuro.search import SearchModule

    cfg = Config()                                   # defaults match the paper's demonstration
    space = DiscreteTaskSpace(points=[-1,-0.5,0,0.5,1],
                              task_ids=["fast_tap","slow_tap","rest",
                                        "low_opac_checker","high_opac_checker"])
    search_module = SearchModule(cfg)
    task_id = search_module.select_next_task(X, y, space, burn_in=False, save_path="decisions/")

End-to-end demonstration on synthetic data: `python -m autoNeuro.run_loop`.

## Tests

    python -m pytest tests/ -q

Covers: strategy and policy behaviour; conformance of the refactored GP-UCB search module to the
verbatim legacy online implementation; metric correctness (direction parameter, equivalence of the
generic contrast to the default metric); task spaces; task adapters; volume sources; stopping rules;
the Gadgetron source protocol (mock server speaking the real ISMRMRD framing); and the
backend-agnostic decision-record schema.

## Optional dependencies

- `torch`, `botorch`, `gpytorch` enable the BoTorch backends (qUCB/qEI).
- `optuna` enables the TPE and NSGA-II strategies.
- `nibabel` is required for NIfTI-based volume sources.
- `nitorch` enables the lazy nitorch volume source (skipped when absent).
- `gadgetron`, `ismrmrd` enable the online Gadgetron source (skipped when absent).

## How to add / remove modules

See `docs/module-guide.md`. Registry pattern: implement the interface → register → select via config → test.
