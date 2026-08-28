# Dashboard plan — live visualisation of the AutoNeuro loop (latency analysis + recommendations)

Owner: `autoneuro-reviewer`. Date: 2026-08-28.
Companion: `manuscript/autoneuro_paper/FIGURES-PLAN.md` (the dashboard reuses
the same rendering code as the paper figures — one code path, two consumers).

## 1. The idea

While a participant is scanned, the experimenter watches a dashboard of what
AutoNeuro is doing internally: pipeline state, volume cadence, motion/QC
traces, the current task and its selection scores, the GP posterior, the
trajectory, calibration flags, identification confidence, and the latency
budget. The offline simulator (`simulate_gadgetron_pipe.py`, the volume
sources) is the development testbed: the dashboard is developed and verified
there first, with zero scanner risk, then run identically in production.

## 2. Latency analysis — where the danger really is

Measured envelope (Results §"Real-Time Pipeline Performance"; TR = 1 s):

| Stage | Cost |
|---|---|
| preprocessing (per volume) | ~128 ms mean, ≤190 ms max |
| GLM (per block) | 2.5 → 7 ms |
| search/selection (per block) | < 20 ms |
| arrival → selection (per TR) | ~130–160 ms ≈ **15% of TR** |
| headroom | ~840–870 ms per TR |

So aggregate CPU headroom is large. **The risk is not total load — it is
*where* and *when* work happens:**

- matplotlib's **import** costs ~200–500 ms and a **full-figure render**
  100–1000 ms — if either runs in the loop process, it blows the TR budget
  immediately.
- Blocking disk I/O (e.g. an unbuffered image save) adds jitter in the ms–tens
  of ms range per event; an unbounded queue leaks memory.
- Even "fast" rendering at TR rate would contend with the real-time processes
  for cores on the Mac Mini.

The fix is structural, not optimisation: **the dashboard is a consumer, never
a producer.** With that rule, the in-loop cost of feeding the dashboard is:

| In-loop telemetry step | Cost |
|---|---|
| serialize a small event dict (2–5 KB JSON) | ~10–50 µs |
| enqueue to a bounded in-memory queue (drop-oldest) | ~µs |
| append one line to a JSONL file (O_APPEND) | ~tens of µs |
| **total added per event** | **< 0.1 ms — ≈ 0.01% of TR** |

That is the entire cost budget the loop is allowed to pay, and it is
measurable and enforceable (see §5).

## 3. Architecture (recommended)

```
AutoNeuro loop process (real-time; must never block)
   └─ TelemetryEmitter (non-blocking, bounded queue, drop-oldest)
        ├─ per-volume events:  FD, DVARS, flags, arrival time, preprocessing ms
        ├─ per-block events:   decision record (ALREADY WRITTEN today),
        │                      posterior, selection values, calibration,
        │                      timings, stopping state
        └─ writes → JSONL telemetry file (and/or ZMQ PUB socket)

Dashboard process (separate OS process; optionally another machine / browser)
   └─ tails the JSONL (or subscribes to ZMQ)
        ├─ TR-rate tier (1 Hz):  text/state panel only — counters, flags,
        │                        current task, latest FD/DVARS — <1 ms CPU
        └─ block-rate tier (~1 per 16 s): full matplotlib panels — posterior,
             trajectory, calibration, timing gauge — 100–300 ms CPU per render
             (= <2% of one core, amortised over the block)
```

Key properties:

1. **The loop only emits.** Emission is non-blocking; if the queue is full,
   events are dropped (telemetry degrades, the experiment never does).
2. **Rendering happens only in the dashboard process** (or on the
   experimenter's machine via a small web view). The loop never imports or
   renders matplotlib.
3. **Zero new in-loop work for block-level panels today:** the decision
   records the search module already writes per block contain posterior,
   selection values, calibration and timings — the dashboard can tail the
   existing `save_path` directory with *no loop changes at all*. Only
   per-volume QC/telemetry is new, and it is the ~µs emission above.
4. **Process isolation is the safety mechanism:** if the dashboard crashes,
   hangs, or eats CPU, the loop is unaffected (it does not wait on the
   dashboard for anything). A watchdog can throttle or kill the *dashboard*.

## 4. Update tiers and render budget

| Tier | Cadence | Content | Cost |
|---|---|---|---|
| State text | every TR (1 Hz) | volume counter, block id, current task, FD/DVARS values + flags, stream health | <1 ms |
| Block figures | every block (~0.06 Hz) | posterior + trajectory + calibration + budget gauge | 100–300 ms per render |
| **dashboard total** | | | **≈ 2–5% of one core; loop adds <0.1 ms/TR** |

Degradation policy (never affects the loop): if the dashboard cannot keep up
(CPU pressure, slow disk), it drops to text-only mode, renders every Nth
block, or pauses — the telemetry file remains complete for offline replay, so
nothing is lost.

## 5. Verification — proving the overhead claim

The dashboard must ship with a measured budget, the same way the Gadgetron
integration did:

1. `tests/test_telemetry_overhead.py` — measures `emit()` p99 over 10k events
   with an 8-entry bounded queue; asserts **p99 < 200 µs** on the dev machine
   (the budget is <0.5 ms/TR with margin).
2. Simulator benchmark: full pipe with telemetry ON vs OFF (100 volumes);
   asserts per-TR preprocessing/selection timings unchanged within noise
   (no in-loop render: matplotlib import is banned from the loop process —
   enforced by a test that scans the loop's imports).
3. Live smoke (Docker rehearsal, like the Gadgetron E2E): simulator +
   dashboard in separate processes; dashboard renders 3 block panels during
   the run; loop timing log shows zero added block-boundary cost.
4. Regression: a latency test already exists in the suite philosophy
   (`test_run_loop.py` smoke); extend it with the telemetry-emission timing.

## 6. What the dashboard shows (panels)

Mapped to the loop stages and to our new results — same render functions as
the paper figures (`manuscript/autoneuro_paper/fig_gen/`):

1. **Pipeline state machine** — dummy / burn-in / active / idle / stopping
   (posterior_argmax probability shown live, E03/A4.1).
2. **Acquisition** — volume counter, inter-arrival jitter vs TR, Gadgetron
   stream health (connected, volumes/s, drops) when online (E06).
3. **QC gate** — FD and intensity-normalised DVARS traces with the
   0.5 mm / 0.5% thresholds and per-volume flags (E04/B1-B2).
4. **Search module** — current task, selection values over the task space,
   GP posterior mean ± sd, trajectory so far, calibration flags (B3).
5. **Confidence** — Monte-Carlo argmax probabilities per task + top-two gap
   from the session audit (B5).
6. **Latency gauge** — per-stage timings vs the TR budget line, live
   (the paper's fig:benchmark, streaming).

## 7. Reuse with the paper-figure work

The `fig_gen/*.py` scripts from FIGURES-PLAN.md are written as
`render_<panel>(data) -> figure` functions with a thin CLI. The dashboard
imports the same functions — so a panel's paper figure and live figure are
generated by identical code (one source of truth, fewer drift bugs).

## 7b. Status (2026-08-28)

- **M1 done**: `scripts/dashboard.py` tails decision records and renders the
  block-rate panels (trajectory, selection heatmap, recorded posterior,
  calibration flags, timing vs TR budget) + `state.txt`; demo run renders
  12 decisions (calibration flag correctly fires on the tiny synthetic demo).
- **M2 done**: `autoNeuro/utils/telemetry.py` TelemetryEmitter (bounded
  drop-oldest queue, background JSONL writer, non-blocking `emit`),
  env-gated wiring in `run_loop.py`; `tests/test_telemetry_overhead.py`
  asserts **emit p99 < 200 µs** (4/4 pass); ON/OFF run_loop comparison shows
  no measurable loop overhead (0.92 s vs 0.90 s mean, within noise).
- Suite: 91 passed / 2 skipped.

## 8. Milestones

- **M1 (no loop changes):** dashboard process tails existing decision-record
  files; panels 4–6; run against the pipe simulator.
- **M2:** `TelemetryEmitter` (bounded queue + JSONL) in the loop; per-volume
  QC events; overhead test (§5.1) green; panels 1–3 live.
- **M3:** full dashboard (block-rate figures + TR-rate text), Docker-rehearsal
  smoke (§5.3), documentation + the on-site checklist entry (run the
  dashboard rehearsal before every session).
- **M4 (optional):** web view (browser on the experimenter's machine) instead
  of local window; multi-run comparison view.

## 9. Recommendations (summary)

1. **Do it — the budget is comfortable, provided one rule holds:** the loop
   emits, the dashboard renders, in separate processes, with a bounded
   drop-oldest queue. Expected cost: **<0.1 ms/TR in-loop (<0.01% of TR)**,
   dashboard ≈ 2–5% of one core.
2. **Start with the zero-risk version (M1):** tail the decision records the
   loop already writes; no in-loop code until the simulator rehearsal proves
   the panels are worth their render cost.
3. **Only then add the per-volume telemetry emitter (M2)** with the p99
   <200 µs regression test as the gate.
4. **Never import matplotlib in the loop process** — enforce by test.
5. **Degrade gracefully:** dashboard throttling/pausing must never be able to
   stall the loop; telemetry remains fully recoverable offline.
