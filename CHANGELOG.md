# AutoNeuro changelog

One entry per git branch merged into `main`. Format:
`branch — date — what changed — verification`.

## baseline — 2026-08-28 — canonical package baseline
- Post-terminology-overhaul state of the canonical AutoNeuro codebase
  (search module vocabulary; docs: terminology, architecture, module-guide, roadmap).
- Verification: `pytest tests/ -q` → 30 passed, 1 skipped.

## feat/bai — 2026-08-28 — best-task identification (roadmap A1.1, A4.1)
- New `autoNeuro/search/strategies/bandit.py`: `LUCBStrategy` (`lucb`) and
  `SuccessiveEliminationStrategy` (`successive_elimination`) — surrogate-free empirical
  bandit strategies for fixed-budget best-task identification: per-task Gaussian
  confidence bounds, unvisited-first exploration, elimination of dominated tasks.
- New stopping rule `PosteriorArgmaxRule` (`posterior_argmax`): fixed-confidence stop
  once the Monte-Carlo posterior probability of the argmax task reaches 1 − δ.
- `SearchModule.should_stop` now feeds the full posterior to `PosteriorArgmaxRule`;
  also fixed a latent `NameError` (rule classes were referenced but not imported).
- Registry: `STRATEGY_REGISTRY` + `get_stopping_rule` extended; config comment updated.
- Tests: `tests/test_bandit.py` (identification success for both strategies,
  unvisited-first behaviour, empty history, `y_var` interface compat);
  `tests/test_stopping.py` (rule behaviour, min-decisions guard, registry,
  SearchModule end-to-end with a clear winner vs flat data).
- Verification: `pytest tests/ -q` → 39 passed, 1 skipped; `python -m autoNeuro.run_loop` smoke OK.
