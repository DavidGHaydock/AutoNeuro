# Live Dashboard — optional extension plugin (design & spec)

Owner: `autoneuro-reviewer`. 2026-09-02. Target: **`paper-state`** (git tag
`paper-state` @ `01fd1f5`). Companion: `docs/dashboard-plan.md` (2026-08-28;
its M1/M2 are already implemented — this document turns the remaining M3/M4
into a plugin spec). Status: **DESIGN/SPEC — no code written yet** (human:
"we need design and spec made first").

## 1. Purpose

An experimenter-facing GUI that presents the real-time state of the AutoNeuro
loop while a participant is scanned: pipeline state, volume cadence, motion/QC
traces, the current task and its selection scores, the GP posterior, the
trajectory, calibration flags, identification confidence, and the latency
budget. It must make the loop **readable at a glance** without ever touching
the loop's real-time budget.

## 2. Hard rules (carried from dashboard-plan.md §3–4)

1. **Consumer, never producer.** The loop only emits; the dashboard renders, in
   a separate OS process (optionally a separate machine/browser). Loop cost:
   `emit()` p99 < 200 µs (already tested; `tests/test_telemetry_overhead.py`).
2. **Never import matplotlib in the loop process** (enforced by test).
3. **Bounded drop-oldest telemetry queue** — a slow dashboard degrades the
   dashboard, never the experiment.
4. **Optional plugin**: off by default; env-gated wiring (`AUTONEURO_TELEMETRY`);
   a missing plugin import must never break the core.

## 3. What already exists (paper-state)

- `autoNeuro/utils/telemetry.py` — `TelemetryEmitter(path, maxlen=1024)`,
  `emit(event_type, payload)` non-blocking, background JSONL writer, `drops()`
  counter. JSONL schema (v0): `{"t": <unix>, "type": "block", "block_idx": N,
  "task": x, "selection_ms": y}` and `{"type": "volume_qc", "volume_idx",
  "fd", "dvars", "preproc_ms", ...}`.
- `scripts/dashboard.py` (M1) — separate process; tails decision-record dirs;
  renders block-rate panels (trajectory, selection values, recorded posterior,
  calibration flags, per-block timing) + writes `state.txt`; `--once/--interval/--dir/--out`.
- Decision records per block (search module already writes them).
- Reference UI code: `original-work/autoneuro/visualizer/` (archived Dash app
  from the original project — panels: preprocessing example, trajectories,
  posterior) — reuse its *panel concepts*, not its runtime.
- Replay data for development/demo: the recovered 8-run records under
  `autoneuro/data/autoneuro-demonstration/derivatives/` (logs + decision
  records + pickles) — the dashboard can replay a real experiment without a
  scanner.

## 4. Plugin shape

New optional package **`autoneuro-dashboard`** (separate repo in this project,
sibling to the codebase; installed as `pip install -e .[dashboard]` of the
core, or standalone). Layout:

```
autoneuro-dashboard/
├── pyproject.toml            # optional extra; depends on matplotlib only
├── autoneuro_dashboard/
│   ├── tailer.py             # JSONL / decision-dir tailing (same as scripts/dashboard.py)
│   ├── state.py              # TR-rate state panel (text) + state.txt
│   ├── panels/               # block-rate panels — reuse render fns from
│   │                         #   manuscript/autoneuro_paper/fig_gen/ (one code path)
│   │   ├── posterior.py  trajectory.py  selection.py  calibration.py
│   │   ├── qc_traces.py   latency_budget.py  confidence.py
│   └── web.py                # M4: minimal HTTP server + single-page browser UI
└── tests/                    # replay fixtures from the recovered logs (hashed)
```

## 5. The two update tiers (render budget)

| Tier | Cadence | Content | Cost |
|---|---|---|---|
| State text | every TR (1 Hz) | volume counter, block id, current task, FD/DVARS values + flags, stream health, selection_ms | < 1 ms |
| Block figures | every block (~0.06 Hz) | posterior, trajectory, selection values, calibration, QC traces, latency gauge, confidence | 100–300 ms/render |

Degradation ladder (dashboard-side only): full → figures every Nth block →
text-only → paused. Telemetry JSONL remains complete for offline replay.

## 6. Web UI (M4)

- Small HTTP server (`http.server`-based or FastAPI — **open question Q1**)
  serving one page: left column = TR-rate state strip; main grid = block-rate
  panels (PNG-refreshed plots or Plotly; **open question Q2**); top bar =
  run selector + replay controls (pause/step/speed).
- Runs on the **experimenter's** machine/second monitor; browser connects to
  `http://<experimenter-host>:<port>`. Never on the participant display.
- Replay mode = same page pointed at a directory (`--replay
  data/autoneuro-demonstration/derivatives/sub-01/...`), stepping through a
  real run — this is the demo path for the human.

## 7. Verification (before it ever runs live)

1. Replay smoke on the recovered 8 runs (all panels render; timings match the
   reproduced E10 numbers — 128 ms mean preprocessing, GLM 5 ms, cadence 1.000 s).
2. Simulator rehearsal (pipe simulator + telemetry ON/OFF; loop timings
   unchanged within noise — dashboard-plan §5.2).
3. Overhead regression re-run (`pytest tests/test_telemetry_overhead.py`).
4. UI sanity: panels shown to the human via the harness rendering tools
   (`figure_gallery` / `plot_chart` / `compare_images`) before the web UI.
5. On-site checklist entry (dashboard rehearsal before each session) — same
   discipline as `scripts/verify_gadgetron.py`.

## 8. Milestones

- **P1 — package skeleton + replay CLI**: tailer + state + panels (block-rate
  first); `autoneuro-dashboard replay --dir <run>` works on the recovered data.
- **P2 — web UI**: single page, TR-tier strip + block panels, replay controls.
- **P3 — live per-volume QC**: volume_qc telemetry panels (FD/DVARS traces,
  flags) with the 0.5 mm / 0.5% thresholds.
- **P4 — rehearsal + docs**: simulator rehearsal (verification §7.2), README,
  on-site checklist entry, plugin contract test (core runs with plugin absent).

## 9. Open questions for the human

- **Q1** Web stack: minimal stdlib server + vanilla JS (zero deps) vs FastAPI + Plotly (richer, more deps)?
- **Q2** Plotting in the browser: server-rendered PNG panels (reuses fig_gen code exactly) vs client-side Plotly (interactive zoom/hover)?
- **Q3** Deployment host: experimenter laptop (browser only) vs the presentation Mac Mini (server + browser)?
- **Q4** Should the dashboard also embed the Gadgetron stream-health panel (volumes/s, connection state) as a first-class panel? (E06 verified the source; the data is available at the seam.)
