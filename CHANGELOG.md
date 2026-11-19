# AutoNeuro changelog

One entry per git branch merged into `main`. Format:
`branch — date — what changed — verification`.

## feat/gadgetron-source — 2026-08-28 — online Gadgetron (ISMRMRD) volume source + verification process
- New `autoNeuro/processing/volume_sources/gadgetron_source.py`
  (`GadgetronVolumeSource`, registry `gadgetron`): Gadgetron-4 external-module
  topology — the server connects out to the bound port; XML config + ISMRMRD
  header handshake via the gadgetron Python client; header-ordered slice
  assembly (per-slice streams, `n_slices` config), whole-volume image messages,
  image-array (batch) messages, actionable error on raw k-space acquisitions,
  complex→magnitude conversion, per-volume (volume, meta) with TR / series /
  timestamp / matrix metadata; synchronous `start()` binding (port control,
  clear bind errors). The acquisition seam stays site-agnostic: Gadgetron is
  one registry option among offline / directory_watcher / bids_replay /
  nitorch.
- Verification process (the established way to confirm the integration before
  and at every scanner site): `tests/test_gadgetron_source.py` — 5
  protocol-level tests against a mock server speaking the REAL Gadgetron
  framing (handshake, out-of-order slice assembly, 3-D messages, image arrays,
  raw-k-space error, registry); `scripts/verify_gadgetron.py` — Layer A
  protocol self-test + Layer B deployment check (client version, server
  reachability, listen-verify cycle) + on-site checklist;
  `docs/gadgetron-integration.md` — topology, config, troubleshooting.
- Docs: architecture.md (site-agnostic acquisition seam), module-guide.md,
  terminology.md, config.py comment.
- Verification: `pytest tests/ -q` → 87 passed, 2 skipped (gadgetron client
  installed in the dev env; skips remain the documented botorch/nitorch
  optional-dependency skips).

## feat/review-r02-fixes — 2026-08-28 — R02 remediation (10 review findings)
- `processing/qc.py`: `dvars(..., normalize=True)` computes Power-style
  intensity-normalized DVARS (each volume scaled by its own mean;
  fraction-of-signal units, scale-invariant; raw RMS kept as `dvars(...
  normalize=False)`); `flag_volume` now flags on normalized DVARS by default
  with `dvars_threshold=0.005` (0.5% signal change, Power et al. 2012
  convention) and also returns `dvars_raw`.
- `search/strategies/safe.py`: the `safe` wrapper now **requires** a
  `safety_fn` (ValueError when missing) — a permissive default silently
  disabled the constraint.
- `processing/volume_sources/`: real keyed `VOLUME_SOURCE_REGISTRY` +
  `get_volume_source` (offline / directory_watcher / bids_replay / nitorch);
  new `OfflineVolumeSource` (lazy 4-D NIfTI replay via nibabel with per-volume
  affine / voxel-size metadata), closing the gap between the `volume_source`
  config key and the code.
- Code nits: removed unused `T = max(len(y), 1)` in `bandit.py`; corrected the
  KG docstring ("Riemann grid with Gaussian weights", not Gaussian quadrature).
- Docs: `terminology.md` (strategy registry list, stopping-rule row,
  volume-source row), `module-guide.md` (test count; volume-source registry
  wording), `roadmap.md` (A1.1/A1.5/A2.1 delivered-scope notes; A4.1 citation
  "Lorenz & Monti"; §D released-item annotations), `config.py` comments
  (posterior_argmax, nitorch).
- Tests: `test_qc.py` (+3: normalized DVARS, scale invariance, default
  threshold flagging), `test_safe.py` (safety_fn required), 
  `test_volume_sources.py` (+2: registry dispatcher, offline NIfTI replay).
- Verification: `pytest tests/ -q` → 82 passed, 2 skipped; nitorch source tests
  3/3 under the nitorch venv; run_loop smoke OK.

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

## feat/kg-policy — 2026-08-28 — knowledge-gradient selection (roadmap A3.1)
- New `KnowledgeGradientPolicy` (`kg`): one-step lookahead — expected gain in the best
  posterior mean from one more observation at each candidate task; deterministic
  Gaussian quadrature (no RNG); uses the full posterior covariance and predictive
  observation variance when the surrogate provides them, marginal approximation otherwise.
- `SklearnGPBackend` gains `posterior_cov` and `observation_variance` (latent variance +
  learned White-kernel noise, data units); `SearchStrategy` passes these to the selection
  policy when available; all policies accept `**kwargs` (interface compat).
- `GPUCBStrategy` accepts `selection_policy="kg"`; config comment updated.
- Tests: `test_policies.py` (prefers high variance at equal means, joint-update coupling,
  determinism, kwargs compat), `test_strategies.py` (KG end-to-end with backend,
  unknown-policy guard).
- Verification: `pytest tests/ -q` → 45 passed, 1 skipped; `python -m autoNeuro.run_loop` smoke OK.

## feat/contextual-gp — 2026-08-28 — temporal GP surrogate (roadmap A1.4)
- New `TemporalGPBackend` / `TemporalGPStrategy` (`gp_temporal`): GP over
  (task coordinate, block index) with per-dimension length scales, so the response
  surface may drift within a session (habituation, fatigue, learning). The posterior
  is always evaluated at "now" (the next block index), so the strategy interface is
  unchanged; selection policies ucb/ei/thompson/bald/kg supported.
- Registry: `STRATEGY_REGISTRY["gp_temporal"]`.
- Tests: `tests/test_contextual.py` (drift tracking beats vanilla GP on a seeded
  drifting surface, valid selection, determinism, no-drift robustness, state).
- Verification: `pytest tests/ -q` → 50 passed, 1 skipped; `python -m autoNeuro.run_loop` smoke OK.

## feat/heteroscedastic-wiring — 2026-08-28 — per-observation noise plumbing (roadmap A2.1)
- `SearchStrategy.select_next/selection` and `SearchModule.select_next_task` now accept
  an optional `y_var` (per-block metric variances), forwarded to the surrogate's fit;
  decision records gain an `observation_variances` field.
- New `GPFixedNoiseStrategy` (`gp_fixednoise`): GP-UCB over the FixedNoiseGP backend
  (per-sample alpha), so blocks with large GLM standard errors are down-weighted;
  selection policies ucb/ei/thompson/bald/kg supported.
- Interface compat: random and Optuna-TPE strategies accept (and ignore) `y_var`.
- Tests: `tests/test_heteroscedastic.py` (alpha forwarding, posterior reflects
  observation noise, SearchModule record round-trip, y_var compat across strategies).
- Verification: `pytest tests/ -q` → 54 passed, 1 skipped; `python -m autoNeuro.run_loop` smoke OK.

## feat/safe-search — 2026-08-28 — safety-constrained selection (roadmap A1.5)
- New `SafeSearchStrategy` (`safe`): SafeOpt-style wrapper around any surrogate-based
  base strategy — a user-supplied `safety_fn(posterior, task_space)` returns
  P(safe | task); only tasks with P(safe) >= threshold are eligible. If nothing is
  safe, falls back to the highest-safety task so the loop never stalls.
- Composes with `gp_ucb`, `gp_fixednoise`, `gp_temporal`; forwards `y_var`.
- Registry: `STRATEGY_REGISTRY["safe"]` (kwargs: base_name, base_kwargs, safety_fn, threshold).
- Tests: `tests/test_safe.py` (constraint never violated over 10 rounds, fallback,
  unconstrained equality, surrogate-base requirement, y_var forwarding).
- Verification: `pytest tests/ -q` → 59 passed, 1 skipped; `python -m autoNeuro.run_loop` smoke OK.

## feat/calibration-review — 2026-08-28 — surrogate calibration review (roadmap B3)
- New `autoNeuro/search/calibration.py`: `calibration_summary(X, y, strategy)` —
  chronological-holdout calibration check (fit on the first blocks, evaluate
  standardized residuals z = (y - mu)/sd on the last blocks): interval coverage
  (68%/95%), mean |z|, predictive sd at holdout, and flags for miscalibration
  (coverage_95 < 0.8) and degenerate fits (zero predictive uncertainty with varying
  data). Returns None when no surrogate or insufficient data.
- Decision records now carry a `calibration` block (computed per selection), so every
  run is auditable from its saved records.
- Tests: `tests/test_calibration.py` (well-specified pass, drift-induced flag,
  too-small guard, no-surrogate guard, record round-trip).
- Verification: `pytest tests/ -q` → 64 passed, 1 skipped; `python -m autoNeuro.run_loop` smoke OK.

## feat/session-audit — 2026-08-28 — session-end audit report (roadmap B5)
- New `autoNeuro/search/audit.py`: `audit_session(X, y, task_space, strategy)` →
  per-task visit statistics and mean metrics, posterior-mean map, Monte-Carlo argmax
  probabilities, identification confidence and top-two gap, plus the calibration
  review (B3). Self-contained: refits the surrogate on the full history. Works with
  surrogate-free strategies (posterior section omitted). `write_audit_report` emits
  `audit_report.json`.
- Tests: `tests/test_audit.py` (structure and consistency with posterior-mean argmax,
  surrogate-free omission, JSON round-trip, high confidence on a clear winner).
- Verification: `pytest tests/ -q` → 68 passed, 1 skipped; `python -m autoNeuro.run_loop` smoke OK.

## feat/qc-gate — 2026-08-28 — volume/block QC scoring + nitorch Stage-1 loader (roadmap B1/B2)
- New `autoNeuro/processing/qc.py`: DVARS (RMS temporal difference), framewise
  displacement (translations + radius-scaled rotations), `flag_volume` (per-volume
  review-gate flag) and `block_qc` (per-block accept/reject verdict) — the scoring
  primitives for the B1 realignment/quality gate and the B2 block-level metric veto.
- New optional `NitorchVolumeSource` (Stage 1 of the nitorch integration review):
  lazy 4-D NIfTI replay via `nitorch.io.map` — one volume in RAM at a time, affine and
  voxel-size metadata per volume; informative ImportError without nitorch; registered
  in the volume-source registry; `(volume, meta)` protocol unchanged.
- Tests: `tests/test_qc.py` (DVARS/FD/flag/block verdicts), `tests/test_nitorch_source.py`
  (array4d path always; NIfTI path skipped without nitorch).
- Manual verification (nitorch-venv, real nitorch install): 4 volumes streamed lazily
  from a 4-D NIfTI, affine (4,4) and voxel-size metadata per volume.
- Verification: `pytest tests/ -q` → 77 passed, 2 skipped; run_loop smoke OK.

## docs/roadmap-status — 2026-08-28 — implementation status + docs sync
- `docs/roadmap.md`: implementation-status section mapping every roadmap item to its
  branch, with deferred items and reasons (BOED, preference search, multi-task GP,
  TabPFN/CNP meta-training, robust GP, Kalman metric, DKL, high-dim BO, MES, portfolio,
  drift monitor, cross-subject review).
- `docs/architecture.md` and `README.md`: refreshed strategy / selection-policy /
  stopping-rule / review-tooling lists to match `main`.
- Verification: `pytest tests/ -q` → 77 passed, 2 skipped on `main` after merge.

## feat/kalman-metric — 2026-11-18 — sequential AR(1)-noise Kalman GLM metric (roadmap A2.4)
- New `autoNeuro/processing/metrics/kalman_diff.py`: `TwoRegionsGLMKalman`, a
  state-augmented AR(1)-noise Kalman filter for the block-level two-region contrast.
  State = GLM betas + current AR(1) innovation; observation `y_t = x_t^T beta + e_t`
  with `e_t = rho e_{t-1} + eta_t`. `rho` and the innovation variance are estimated
  per block from the OLS residuals of the history in hand (the same per-block refit
  cadence as the OLS metric), so the filter is the sequential analogue of AR(1)
  prewhitening. z-scores come from the Gaussian posterior, which deflates the OLS
  variance inflation under autocorrelated noise — the mechanism behind the paper's
  measured 0.62 attenuation.
- Registered as `two_regions_glm_kalman`; the `region_order` direction parameter
  mirrors `two_regions_glm_diff`.
- Tests: `tests/test_kalman_metric.py` — beta recovery under AR(1) noise, variance-
  inflation deflation vs OLS, white-noise equivalence with OLS, direction mirror,
  registry.
- Verification: `pytest tests/ -q` → 91 passed, 3 skipped.

## feat/mes-policy — 2026-11-18 — max-value entropy search policy (roadmap A3.2)
- New `MESPolicy` in `autoNeuro/search/strategies/policies.py`: max-value entropy
  search (Wang & Jegelka 2017) on the same surrogate machinery as the knowledge
  gradient — scores the expected information gain about the posterior maximum via
  the Gumbel max-value sampler, constrained to exceed the maximum posterior mean
  (the function maximum cannot fall below the largest mean), which removes the
  lower-tail numerical pathology of the raw sampler. Reproducible across calls
  (fixed seed advanced by `step`), accepts the lookahead kwargs for interface
  compatibility.
- Exported from `autoNeuro.search.strategies`; tested in `tests/test_policies.py`
  (variance preference, max preference under tied variances, determinism, step
  advance, kwarg tolerance).
- Verification: `pytest tests/ -q` → 91 passed, 3 skipped.

## feat/drift-monitor — 2026-11-18 — stream-level drift / regime-change monitor (roadmap B4)
- New `autoNeuro/search/drift.py`: `PageHinkley` change detector (both polarities —
  upward and downward mean shifts) and `DriftMonitor`, the B4 stream-level monitor
  over the per-block metric stream. Each update returns a verdict
  (changed / block / mean-before / direction), and flagged regimes accumulate in a
  record for the session audit (B5). Dependency-free and online; the search module
  can act on the flag (schedule change or stop) per the roadmap hook.
- Tests: `tests/test_drift.py` — step-change flagging, parameter validation,
  regime records, downward drift, detector reset behaviour.
- Verification: `pytest tests/ -q` → 101 passed, 3 skipped.

## feat/robust-veto — 2026-11-18 — block-level outlier veto (roadmap A2.3, partial)
- New `autoNeuro/search/robust.py`: `mad_veto` (|y - median| <= k * 1.4826 * MAD),
  `qc_veto` (drops blocks whose per-volume QC verdict is "reject") and
  `veto_outliers`, which screens the observation history before the surrogate fit
  and reports how many blocks were vetoed. Dependency-free; `k` configurable
  (raise it for small, clean streams). The robust t-likelihood surrogate remains
  deferred per the roadmap scope note.
- Tests: `tests/test_robust.py` — gross-outlier removal, clean-stream retention,
  QC-verdict dropping, combined rules, report contents.
- Verification: `pytest tests/ -q` → 106 passed, 3 skipped.

## feat/portfolio — 2026-11-18 — GP-Hedge portfolio across the policy family (roadmap A3.3)
- New `autoNeuro/search/strategies/portfolio.py`: `PortfolioStrategy` hedges across
  UCB/EI/Thompson/BALD/KG/MES (GP-Hedge, Hoffman et al. 2011). Each block combines the
  policies' standardised scores with softmax weights; weights update with the
  full-information reward proxy — the observed metric for the policy whose candidate was
  selected, the posterior mean at each other policy's candidate. Registered as
  `portfolio`; `mes` also added as a `selection_policy` option on the GP-UCB and
  fixed-noise strategies.
- Tests: `tests/test_portfolio.py` — peak concentration, weight shift toward the
  exploiting family, reproducibility, empty-policy validation, registration.
- Verification: `pytest tests/ -q` → 111 passed, 3 skipped.

## feat/cross-subject — 2026-11-18 — cross-subject consistency review (roadmap B6)
- New `autoNeuro/search/cross_subject.py`: `leave_one_subject_out` — for each
  subject, fit the sklearn surrogate on every other subject's records and score
  the held-out subject's per-task means against the transferred prediction
  (correlation + RMSE per fold, overall summary) — and `run_drift`, the
  per-run drift summary (trend slope + time correlation) complementing the B4
  stream monitor. Offline, dependency-free, on the same surrogate the loop runs.
- Tests: `tests/test_cross_subject.py` — shared-shape recovery, per-fold
  reporting, drift trend detection.
- Verification: `pytest tests/ -q` → 114 passed, 3 skipped.

## docs — 2026-11-18 — strategy-per-regime table (A2.6, documented) + plugin merges
- `docs/roadmap.md`: A2.6 strategy-per-regime table mapping each experiment
  regime to the delivered strategy (BAI policies, temporal GP, portfolio, safe
  search, Optuna adapters, Kalman metric, LSO review) with the high-dim
  directions (TuRBO/SAASBO/REMBO) documented as future work.
- Merged the two extension-plugin branches to `main`: `autoneuro-psychopy`
  (P2 complete — full backend, process wrapper, CSV/JSONL logging, parity
  tests) and `autoneuro-dashboard` (P1 skeleton — tailer + state; the P2 web
  UI is queued on the spec's open questions Q1-Q4 for the human).
- Verification: `pytest tests/ extensions/autoneuro-psychopy/tests/ -q` →
  120 passed, 3 skipped.

## feat/metrics-gap — 2026-11-19 — the paper's remaining built-in metrics
- Closes the "seven metrics" claim: `percent_signal_change` (per-block change
  vs a baseline window), `pair_correlation` (two regions' block time series),
  `dysco_entropy` (von Neumann entropy of the trace-normalised delay-embedding
  autocorrelation within each block, the single-series DySCo-style form) and
  `weighted_sum` (weighted combination of any metric instances), all
  registered in `METRIC_REGISTRY` — plus `behavioral_d_prime` and
  `behavioral_tap_rate` completing the "hit rate, d-prime or tap rate"
  behavioural summary claim.
- Tests: `tests/test_extra_metrics.py` — baseline-relative change, block
  coupling recovery, entropy bounds, weighted combination, registry exposure,
  behavioural variants.
- Verification: `pytest tests/ -q` → 120 passed, 3 skipped.

## feat/ar1-prewhitening — 2026-11-19 — AR(1) prewhitening in the metric module
- Closes the paper's prewhitening claim: `two_regions_glm_prewhitened` refits
  the two-region GLM after Cochrane-Orcutt quasi-differencing (rho from the
  lag-1 autocorrelation of the OLS residuals of the history in hand), so the
  z-scores are computed under approximately white residuals. Under AR(1)
  noise the z-scores attenuate relative to OLS — the mechanism behind the
  paper's measured 0.62 attenuation. Sits alongside the sequential Kalman
  path (`two_regions_glm_kalman`, A2.4).
- Tests: `tests/test_prewhitened_metric.py` — white-noise equivalence with
  OLS, AR(1) attenuation, direction mirror, registry.
- Verification: `pytest tests/ -q` → 124 passed, 3 skipped.

## feat/length-scale-warning — 2026-11-19 — learned-length-scale bounds warning
- Closes the Online-Methods footnote: `warn_on_bound_length_scale` fires a
  UserWarning after each GP fit when any learned Matern length scale reaches
  its configured bounds (within 1% of the range), indicative of potential
  over- or under-fitting. Wired into `SklearnGPBackend.fit`.
- Tests: `tests/test_length_scale_warning.py` — bound-touching fit warns,
  well-resolved surface does not.
- Verification: `pytest tests/ -q` → 126 passed, 3 skipped.

## feat/synthseg — 2026-11-19 — SynthSeg segmentation integration (optional dep)
- Closes the Online-Methods claim: `autoNeuro/processing/synthseg.py` provides
  `SynthSegSegmenter` (lazy synthseg import with an informative ImportError,
  FreeSurfer-style label mapping to GM/WM/CSF masks) and `erode_mask` (the
  paper's scipy binary-erosion step). Same optional-dependency pattern as the
  nitorch volume source.
- Tests: `tests/test_synthseg.py` — label mapping with a mocked synthseg,
  informative ImportError, erosion behaviour.
- Verification: `pytest tests/ -q` → 129 passed, 3 skipped.

## feat/benchmark-engine — 2026-11-19 — offline benchmarking engine in the toolbox
- Closes the "toolbox contains offline simulation capabilities" claim:
  `autoNeuro/benchmark.py` runs every registered strategy on a task space
  against a synthetic response surface (or a recorded replay environment)
  with an experimenter-chosen burn-in, reporting per-strategy, per-seed
  records: final cumulative regret vs the true surface, post-burn-in on-best
  fraction, mean metric and the trajectory. Reproducible with fixed seeds.
- Tests: `tests/test_benchmark_engine.py` — adaptive-vs-baseline regret and
  on-best fraction, replay environment, seed reproducibility, record schema,
  input validation.
- Verification: `pytest tests/ -q` → 134 passed, 3 skipped.

## feat/presentation-seam — 2026-11-19 — presentation module in paper-state
- Closes the "no presentation module" gap: `autoNeuro/presentation/` carries
  the plan schema (the reference event dicts), the default headless
  `PresentationExecutor` (status events per the main-loop contract) and
  `run_presentation_manager_process` with the reference cmd/status pipe
  contract. The Pyglet rendering implementation remains scanner-original; the
  full PsychoPy backend is the `autoneuro-psychopy` plugin (P2).
- Tests: `tests/test_presentation_seam.py` — plan parity, event validation,
  process contract.
- Verification: `pytest tests/ -q` → 137 passed, 3 skipped.

## feat/exact-replay — 2026-11-19 — exact-replay verifier in the toolbox
- Closes the Supp-Table-2 machinery gap: `autoNeuro/search/exact_replay.py`
  re-runs the toolbox's own selection block-by-block over a recorded history
  (GP refit on the observations in hand, kappa schedule, posterior, UCB) and
  compares every quantity against the recorded decisions, reporting the max
  absolute difference per quantity (kappa, mu, sigma, ucb) and the count of
  matched choices — the "to within numerical precision" claim, reproducible
  from the toolbox alone.
- Tests: `tests/test_exact_replay.py` — identical reproduction matches to
  machine precision, perturbed records reported, record schema.
- Verification: `pytest tests/ -q` → 140 passed, 3 skipped.

## feat/deep-surrogate — 2026-11-19 — functional deep surrogate in the registry
- Closes the "deep-learning surrogates can be registered in the same way"
  claim: `autoNeuro/search/strategies/deep.py` delivers `EnsembleMLPBackend`
  (bootstrap-ensemble MLP trained on the session's own history — no
  meta-training corpus — with epistemic uncertainty as the ensemble spread
  plus a residual noise floor) and the `deep_mlp` strategy (UCB/EI/Thompson/
  BALD/KG/MES over that surrogate), registered in `STRATEGY_REGISTRY`. The
  meta-learned CNP path remains a documented stub (`cnp.py`) pending an
  in-house corpus, per its scope note.
- Tests: `tests/test_deep_surrogate.py` — posterior shape/state, peak finding
  vs random on the canonical surface (via the benchmark engine),
  reproducibility, registry.
- Verification: `pytest tests/ -q` → 144 passed, 3 skipped.

## feat/dashboard-plugin P2 — 2026-11-19 — offline web UI (the human's acceptance path)
- `autoneuro_dashboard/web.py`: single-page offline dashboard — stdlib
  ThreadingHTTPServer, inline HTML/CSS/vanilla-SVG (no CDN, no external
  resources), TR-tier state strip, task-trajectory / selection-values /
  posterior panels, replay controls (play/pause, step, speed, block slider).
  `python -m autoneuro_dashboard --replay <run_dir>` serves it on
  http://127.0.0.1:8055.
- `autoNeuro/benchmark.py`: the engine now writes dashboard-readable
  `agent_decision_block*.json` records (the search module's schema) when
  `record_dir` is given — so an offline benchmark run replays straight into
  the GUI.
- Tests: `extensions/autoneuro-dashboard/tests/test_web_p2.py` — page serves
  offline, state/records endpoints over a benchmark replay, 404 handling.
- Verification: full suite → 153 passed, 3 skipped.

## feat/preprocessing-module — 2026-11-19 — interchangeable preprocessing module slot
- The paper lists preprocessing among the seven swappable module slots, but
  paper-state had no preprocessing module at all (the realignment/masking/
  nuisance steps were mixed into the scanner pipeline). This branch extracts
  them behind one interface:
  `autoNeuro/processing/preprocessing.py` — `Preprocessor.preprocess(volume,
  meta) -> (volume, meta)` with a step registry (rigid realign, mask,
  smoothing, nuisance regressors), a chained `PipelinePreprocessor`, the
  `get_preprocessor` factory and `preprocessing` / `preprocessing_kwargs`
  config keys. The realign step is a coarse-to-fine 6-DoF intensity
  registration (scipy L-BFGS-B, cubic interpolation) reporting motion
  parameters and the RMS displacement per volume.
- Tests: `tests/test_preprocessing_module.py` — translation recovery +
  order-of-magnitude RMS reduction, mask application/validation, smoothing,
  nuisance means, pipeline chaining with meta flow, registry, config
  round-trip.
- Verification: `pytest tests/ -q` → 151 passed, 3 skipped.

## testing/dashboard-p3 — 2026-11-19 — per-volume QC panel (dashboard P3)
- `/qc` endpoint serves the volume_qc telemetry (FD/DVARS/preproc) with the
  spec's 0.5 mm / 0.5% thresholds; the single page gains a QC panel (FD and
  DVARS traces with threshold lines, vanilla SVG). `serve(...,
  telemetry=<jsonl>)` and `--telemetry` on the CLI.
- `scripts/offline_demo.py` now emits the volume_qc telemetry JSONL (FD from
  the realign parameters, DVARS from consecutive-volume RMS) and prints the
  dashboard command with `--telemetry`.
- Tests: `/qc` endpoint over a synthetic telemetry file.

## testing/psychopy-p3 — 2026-11-19 — dashboard bridge for the presentation plugin (P3)
- `extensions/autoneuro-psychopy/autoneuro_psychopy/bridge.py`:
  `tail_presentation_log` + `presentation_strip` — file-tail bridge reading the
  plugin's experiment JSONL (stimulus/instructions/audio/rest/response/done)
  with zero dependencies (ZMQ PUB stays optional per the spec).
- Dashboard: `--presentation <jsonl>` + `/presentation` endpoint + a
  "Presentation strip" panel (stimulus timeline, red response markers) in
  vanilla SVG.
- Tests: bridge parsing, dashboard endpoint.

## testing/dashboard-p4 — 2026-11-19 — rehearsal checklist + plugin-isolation contract
- `tests/test_plugin_isolation.py`: the core imports neither extension plugin
  (and never psychopy) — the optional-plugin contract enforced by test.
- Dashboard README: run instructions, degradation ladder, on-site rehearsal
  checklist (the offline_demo → dashboard path).

## testing/psychopy-p4 — 2026-11-19 — timing gate + swap discipline docs
- Headless timing-gate test (durations respected, small per-event overhead —
  the spec's §6.2 discipline) and the P4 README (swap test, timing report,
  on-site checklist).

## testing/psychopy-p4 (console round 2) — 2026-11-19 — richer panels + real-run replay
- `tailer.normalize_record`: maps the scanner-original legacy record schema
  ({acquisition, predictions, optimum}) onto the dashboard's fields, so the
  recovered 8-run records replay in the GUI as-is.
- `/state` now carries the selection policy, kappa and per-block selection
  wall time; the demo writes a presentation JSONL (one stimulus event per
  presented block) and the benchmark records measure selection_ms.
- Tests: legacy-record normalisation, enriched state endpoint.
- Full suite: 167 passed, 3 skipped.

## testing/offline-tool — 2026-11-19 — the paper's offline tool, operational in the console + GUI
- `autoNeuro/offline.py`: `load_recorded_run` (the recovered run pickles),
  `replay_battery` (the paper's seven policies over a recorded run with the
  history-in-hand regret definition, on-best fractions, mean ranks and
  decision times), `ablate` (the one-change-at-a-time battery: kappa0,
  schedule, length-scale bounds, smoothness, burn-in) and `ar1_reanalysis`
  (attenuation ratio, best-task changes, rhos).
- Strategies: `bandit_ucb1` (UCB1, c=1) and `bandit_thompson` (Thompson,
  prior sd 10) + `fixed` (the paper's baselines), registered; the
  BenchmarkEngine gained per-label strategy specs, the empirical
  (history-in-hand) regret mode, mean ranks and selection timing.
- Dashboard: `--runs` mode with a run selector, and the legacy records'
  string-encoded dicts are parsed (real-run replay works).
- CLI: `scripts/offline_tool.py replay|ablate` — prints the paper-style
  summary and the `--runs` dashboard command.
- Verified on a real recorded run (sub-01 run02 f-minus-c): the full battery
  runs (gp_ucb regret 0.00 / on-best 1.00, bandits ~3.0-3.4 / 0.75, baselines
  ~24.6-27.6 / 0.19).
- Full suite: 172 passed, 3 skipped.
