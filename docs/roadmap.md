# AutoNeuro — module roadmap (candidate search modules and review pipelines)

Baseline: `docs/terminology.md` (canonical terms), `docs/architecture.md` (seams).
This roadmap lists what the literature offers that has **not** been used for neuroadaptive fMRI
task selection, mapped onto the seams. Priorities: **P0** = high value, low–moderate effort;
**P1** = high value, moderate–high effort; **P2** = research-grade.

## Implementation status (2026-11-18)

Implemented on `main` (one git branch per part; see `CHANGELOG.md`):
A1.1 (`feat/bai`), A1.4 (`feat/contextual-gp`), A1.5 (`feat/safe-search`),
A2.1 (`feat/heteroscedastic-wiring`), A2.4 (`feat/kalman-metric`), A3.1 (`feat/kg-policy`), A3.2 (`feat/mes-policy`), A4.1 (`feat/bai`),
B4 (`feat/drift-monitor`), A2.3 (`feat/robust-veto`, block-level outlier veto; t-likelihood deferred),
A3.3 (`feat/portfolio`, GP-Hedge across the policy family),
B6 (`feat/cross-subject`, leave-one-subject-out transfer check + run drift),
paper-gap closes (`feat/metrics-gap`, `feat/ar1-prewhitening`, `feat/length-scale-warning`,
`feat/synthseg`, `feat/benchmark-engine`, `feat/presentation-seam`, `feat/exact-replay`,
`feat/deep-surrogate` — the manuscript-vs-code reconciliation batch, 2026-11-19),
B1+B2 scoring primitives + nitorch Stage-1 loader (`feat/qc-gate`), B3
(`feat/calibration-review`), B5 (`feat/session-audit`). Scope notes: A1.1 is delivered
as one-pull-per-block empirical adaptations of LUCB / successive elimination (not
literal replications); A1.5 is a safety-constrained wrapper (user-supplied P(safe) ≥
threshold, `safety_fn` required) with SafeOpt's safe-set expansion machinery deferred;
A2.1 is the fixed-noise path (`y_var` → per-observation noise) with hetGP's latent
input-dependent noise model deferred. Review fixes (R02 remediation):
`feat/review-r02-fixes`.

Deferred (documented, not implemented): A1.2 BOED (needs loop-protocol work beyond the
selection-policy seam), A1.3 preference-based search (requires a comparison-query protocol
in the loop), A1.6 multi-task GP (needs a cross-subject corpus; `MultiTaskGPBackend` stub
exists), A2.2 TabPFN/CNP meta-training (heavy optional dependency + corpus; `CNPBackend`
stub exists; paper discussion-ready), A2.5 deep
kernel learning, A2.6 high-dimensional BO,



## A. Search-module candidates (surrogate models / selection policies / framings)

### A1. Framing-level
| # | Candidate | What it is | Priority |
|---|---|---|---|
| A1.1 | **Fixed-budget best-arm identification (BAI)** — LUCB, Successive Elimination, UGapE, racing | A session *is* BAI (identify the best task in ~50 noisy pulls). Gives the right evaluation metric (P(correct identification)) and principled stopping (fixed-confidence). BCI precedent: Zhou et al., TMLR 2024 (arXiv:2305.11908). Delivered as one-pull-per-block empirical adaptations of LUCB / successive elimination (one task pull per block, Gaussian estimated-sd bounds). | **P0** |
| A1.2 | **Bayesian optimal experimental design (BOED)** / variational BED (Foster et al. 2019; Kleinegesse & Gutmann 2020) | Choose the next task to maximise expected information gain; principled generalisation of the BALD policy. | P1 |
| A1.3 | **Preference-based selection** — Preferential BO (González et al. 2017), skew-GP PBO (Takeno et al., ICML 2023), PABBO (ICLR 2025), dueling bandits | Optimise *ordinal* outcomes ("block B felt better than A") for subjective/clinical endpoints. New science for affective neuroadaptive designs. | P1 |
| A1.4 | **Contextual / non-stationary surrogates** — contextual GP-UCB (Krause & Ong 2011), time-indexed kernels, EXP3 fallback | Model drift (habituation, fatigue, learning). Block index as an input dimension is a small change; the paper's own data hint at drift. | P0/P1 |
| A1.5 | **Safe / constrained search** — SafeOpt/StageOpt (Sui et al. 2015, 2018), CVaR-BO, robust BO (Bogunovic et al. 2018) | Constrain exploration to tasks predicted safe (stimulus intensity, comfort). Precedent: SAFE-OPT for DBS parameters (Brain Stimulation 2024). Delivered: P(safe) ≥ threshold wrapper with a required `safety_fn`; SafeOpt's safe-set expansion machinery deferred. | P1 |
| A1.6 | **Multi-task / hierarchical surrogates across subjects** — multi-task GP (Bonilla et al. 2008) | Borrow strength across participants; warm-start each session from earlier subjects. Companion of the CNP path (A2.2). | P1 |

### A2. Surrogate-model level
| # | Candidate | What it is | Priority |
|---|---|---|---|
| A2.1 | **hetGP** — heteroscedastic GP with input-dependent noise (Binois et al. 2018) | Proper model for block-length-dependent metric variance; upgrade of the alpha-array / FixedNoiseGP path. Delivered: the fixed-noise path (`y_var` → per-observation noise); hetGP's latent input-dependent noise model deferred. | **P0** |
| A2.2 | **Meta-learned / in-context surrogates** — CNP/ConvCNP/ANP (Garnelo et al. 2018; Gordon et al. 2020), Transformer Neural Processes for BO (Maraval et al., NeurIPS 2023), **PFNs4BO** (Hollmann et al., ICML 2023), **TabPFN** (Hollmann et al., Nature 2023) | Amortised: one forward pass at decision time; meta-trained on a corpus of response surfaces. `CNPBackend` stub already exists; TabPFN is a drop-in backend. | **P0** for paper discussion; P1 for code |
| A2.3 | **Robust / heavy-tailed GP** (t-likelihood) + block-level outlier veto | Motion spikes / bad blocks must not skew the posterior. | P1 |
| A2.4 | **Kalman / state-space online GLM** (Roche et al. 2004) — filtered-metric path | Whitened, smoothed observation stream into the surrogate; reviewer-offered option (a) for the AR(1) point. Delivered: `TwoRegionsGLMKalman` metric — state-augmented AR(1)-noise Kalman GLM with per-block rho/innovation estimation, slotted into the metric module (the paper's stated seam). | P1 |
| A2.5 | **Deep kernel learning** (Wilson et al. 2016) + embedding kernels | GPs on learned stimulus features for `embedded` task spaces. | P1/P2 |
| A2.6 | **High-dimensional BO** — TuRBO (Eriksson et al. 2019), SAASBO (Eriksson & Jankowiak 2021), REMBO/ALEBO, additive GPs | Regime-appropriate strategies for large/continuous spaces; document a strategy-per-regime table. | P2 (document now) |

### Strategy-per-regime table (A2.6, documented)

| Regime | Recommended (delivered) | Notes |
|---|---|---|
| Small discrete space, fixed session budget (the paper's design) | `gp_ucb` (UCB with log-decay kappa), `lucb` / `successive_elimination` | The session is best-arm identification; BAI policies give principled fixed-budget guarantees. |
| Expected drift within a session (habituation, fatigue) | `gp_temporal` | Block index as an input dimension; pair with the B4 drift monitor to switch schedules on regime change. |
| Policy mis-specification risk (mixed regimes) | `portfolio` (GP-Hedge) | Hedges across UCB/EI/Thompson/BALD/KG/MES; robust when no single policy dominates. |
| Metric variance scales with block length / QC flags | `gp_fixednoise` + `feat/robust-veto` veto | Heteroscedastic noise path (A2.1) plus the MAD/QC block veto (A2.3). |
| Constrained spaces (participant safety, comfort) | `safe` | P(safe) >= threshold wrapper with a required `safety_fn`. |
| Larger or multi-objective spaces | `optuna_tpe` / `optuna_nsga2` | External-library adapters at the same seam. |
| High-dimensional / continuous spaces (future) | TuRBO, SAASBO, REMBO/ALEBO | Not implemented; documented here as the regime-appropriate directions (need torch/botorch). |
| Sequential AR(1)-noise metric stream | `two_regions_glm_kalman` | Kalman metric (A2.4) deflates OLS variance inflation under autocorrelation. |
| Cross-subject transfer questions | B6 LSO review (`search/cross_subject.py`) | Offline leave-one-subject-out transfer check before a multi-subject design. |

### A3. Selection-policy level
| # | Candidate | What it is | Priority |
|---|---|---|---|
| A3.1 | **Knowledge gradient (KG)** (Frazier et al. 2009) | One-step lookahead; beats greedy UCB/EI in tiny budgets (~20–50 blocks). Closed form on discrete grids. | **P0** |
| A3.2 | **Max-value entropy search (MES)** (Wang & Jegelka 2017) | Information-theoretic argmax targeting; the principled version of the BALD-variance heuristic. | P1 |
| A3.3 | **Portfolio / hedged selection** (Hoffman et al. 2011) | Hedge across UCB/EI/KG/TS; robust to policy mis-specification. | P2 |

### A4. Stopping-rule level
| # | Candidate | What it is | Priority |
|---|---|---|---|
| A4.1 | **Fixed-confidence BAI stopping** — posterior-probability-of-argmax test (precedent: Lorenz & Monti, arXiv:1511.07827) | Stop when P(optimal task | data) > 1−δ; upgrades `stable_argmax`/`posterior_variance` with a statistical criterion. | **P0** |

## B. Review pipelines that can slot into the loop

| # | Pipeline | What it does | Slots into | Priority |
|---|---|---|---|---|
| B1 | **Per-volume realignment review gate** | Score each realignment (registration objective, motion parameters, DVARS-like change); reject / fall back (e.g., ANTs QuickRigid → optimisation-based rigid). This is the nitorch integration (see below). | preprocessing → metric | **P0** |
| B2 | **Block-level metric veto** | Statistical gate on each block's metric (GLM SE, leverage, motion summary, robust z); downweight/reject before the surrogate fit. | metric → search module | P1 |
| B3 | **Surrogate calibration review** | Per-decision check of predictive calibration (interval coverage / reliability diagram); flags the amplitude-collapse degeneracy when it recurs; extends the decision-record schema. | search module (logging) | **P0** |
| B4 | **Drift / regime-change monitor** | ADWIN / Page–Hinkley on the metric stream; flags fatigue/learning onset; can trigger schedule change or stop. | search module (stream level) | P1 |
| B5 | **Session-end audit report** | Per-task posterior probabilities, identification confidence, convergence and calibration stats — a machine-generated review artifact per run (systematises the r = 1.000 replay validation). | offline, on decision records | **P0** |
| B6 | **Cross-subject consistency review** | Leave-one-subject-out transfer check of the surrogate; drift across runs. | offline analyses | P2 |

## C. nitorch integration status (completed review)

E01 (per-volume rigid registration benchmark) is concluded; full review archived as artifact
`nitorch-autoneuro-integration-review` (v1); benchmark code under `experiments/E01/`.
Recommendation: (1) adopt the lazy nitorch loader (Stage 1) — near-zero risk; (2) adopt the
prefiltered-cubic resampling fix (largest measured quality win); (3) real-time nitorch realignment
(Stage 2) is feasible but gated on target-hardware validation (CUDA + compiled C backend) before
committing the loop; keep the ANTs path behind the same seam. Risk register and the required
`nitorch_patch.py` (2nd-order Hessian fix, branch `fix` in `nitorch-fork/`) are in the review.

## D. Suggested next release (ranked)

1. TabPFN backend (drop-in surrogate) + KG selection policy + fixed-confidence BAI stopping.
2. hetGP backend (latent-noise model; the FixedNoiseGP fixed-noise path is delivered — A2.1).
3. Contextual GP with block-index input (small change; documents the non-stationarity stance).
4. ~~Calibration review gate (B3) + session-end audit report (B5)~~ — delivered (`feat/calibration-review`, `feat/session-audit`).
5. Per-volume QC gate (B1) — the nitorch project's deliverable (scoring primitives delivered in `feat/qc-gate`; loop wiring pending).
6. ~~SafeOpt-style constraint wrapper (A1.5) on small grids~~ — delivered (`feat/safe-search`); SafeOpt's expansion machinery remains a future option.
7. Preference-based search (A1.3) — new science.
8. CNP meta-training on a synthetic + prior-subject corpus (A2.2) — the real "deep surrogate" milestone.

## References (verified anchors)

- BAI for BCI: Zhou et al., TMLR 2024 — https://mlanthology.org/tmlr/2024/zhou2024tmlr-sequential/
- PFNs4BO / TabPFN: https://pypi.org/project/pfns/ ; transformer-PFN BO — https://link.springer.com/article/10.1007/s00158-025-03987-z
- TNP meta-BO: Maraval et al., NeurIPS 2023 — https://arxiv.org/abs/2305.15930
- PABBO (ICLR 2025): https://mlanthology.org/iclr/2025/zhang2025iclr-pabbo/
- Skew-GP preferential BO (ICML 2023): http://proceedings.mlr.press/v202/takeno23b/takeno23b.pdf
- SAFE-OPT for DBS: https://read.qxmd.com/read/39116891/safe-opt-a-bayesian-optimization-algorithm-for-learning-optimal-deep-brain-stimulation-parameters-with-safety-constraints
- Real-time fMRI QC: https://www.ovid.com/journals/hbmap/fulltext/10.1002/hbm.25010
- Closed-loop fMRI framing (Phil. Trans. R. Soc. B 2024): https://royalsocietypublishing.org/rstb/article/379/1915/20230085
