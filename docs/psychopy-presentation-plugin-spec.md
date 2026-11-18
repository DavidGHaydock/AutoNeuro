# PsychoPy presentation — optional extension plugin (design & spec)

Owner: `autoneuro-reviewer`. 2026-09-02. Target: **`paper-state`** +
the **`scanner-original`** presentation seam. Status: **DESIGN/SPEC — no code
written yet** (human: "we need design and spec made first").

## 1. Purpose

Let AutoNeuro drive stimulus presentation through **PsychoPy** instead of (or
alongside) the Pyglet presentation process, as an optional plugin — giving the
project PsychoPy's mature stimulus toolkit, precise timing (`core.Clock`),
built-in audio and response logging, and its experiment log (CSV via
`DataHandler`) for the dashboard to read.

## 2. Ground truth about the presentation seam

The paper (Methods §System Design) describes three parallel processes — main,
acquisition, presentation — with the presentation process built on **Pyglet**
(visual) + sounddevice/soundfile (audio). That implementation is NOT in the
`paper-state` codebase (it lives in `scanner-original`; the archived
`repo_mirror` carries the reference at `autoNeuro/presentation/presentation_manager.py`,
HEAD `6ca9bda`). The contract, read from that reference:

- **Process**: `run_presentation_manager_process(...)` spawned by main as a
  child process (multiprocessing).
- **Downlink (main → presentation)**: a *presentation plan* — a list of event
  dicts, e.g.
  `{"type": "stimulus"|"playing_audio"|"instructions"|"rest"|"done"|..., "stim_duration": f, "isi_duration": f, "duration": f, "stimulus_data": <bytes|None>}`.
  Main sends the plan via a `Pipe` and waits for a `'running'` status
  (`_send_presentation_plan(...)`, with a `max_wait_time`).
- **Uplink (presentation → main)**: feedback/status events (plan running,
  block completed, button presses), routed over the feedback pipe; main acts on
  block completion to advance the loop.

A PsychoPy backend must therefore implement **the same plan schema and the
same pipe protocol** — then the main loop does not change at all; only the
spawned process target swaps.

## 3. Plugin shape

New optional package **`autoneuro-psychopy`** (sibling repo; installed as an
extra of the core or standalone; `psychopy` is an optional dependency — BSD-3
licensed, distribution-friendly):

```
autoneuro-psychopy/
├── pyproject.toml                # optional-dep: psychopy>=2024.x
├── autoneuro_psychopy/
│   ├── backend.py                # PsychoPyPresentationBackend: plan executor
│   │                             #   (same event dicts), Clock-based timing,
│   │                             #   window/stimuli, sound, keyboard responses
│   ├── process.py                # run_presentation_manager_process replacement
│   │                             #   (same pipe contract as repo_mirror)
│   ├── logging.py                # DataHandler-style CSV log + JSONL events
│   └── bridge.py                 # (optional) ZMQ PUB of stimulus/RT events
│                                 #   for the dashboard plugin
└── tests/                        # plan-schema parity + timing tests (see §6)
```

Selection: config key `presentation_backend: "pyglet" | "psychopy"` in the
paper-state config registry — the presentation seam picks the process target
at startup; default remains `pyglet` (where it exists) so the plugin is
strictly opt-in. **HUMAN DECISION 2026-09-03 (Q1): PsychoPy stays an
OPT-IN extension plugin — it never replaces the default.** Discoverability:
the plugin is linked from the codebase README + the autoneuro docs/wiki (see
the forge-publisher docs-hosting proposal, board #55).

## 4. Design decisions

1. **Own process, always.** PsychoPy's window and event loop must never run in
   the real-time loop process — same isolation the Pyglet version has.
2. **Timing**: per-event onset/offset driven by PsychoPy `core.Clock`
   (stimulus onset accuracy is PsychoPy's core strength); the plan's
   `stim_duration`/`isi_duration` map 1:1 onto the executor's steps.
3. **Display**: the PsychoPy window opens on the **participant** display
   (`win = visual.Window(screen=<participant-screen>)`); the dashboard stays
   on the experimenter display — never the same screen.
4. **Responses**: `psychopy.hardware.keyboard.Keyboard` — button events flow
   up the feedback pipe exactly like the Pyglet version's. (iohub only later,
   and only inside the plugin — see the Q3/Q4 clean-separation decision.)
5. **Audio**: `psychopy.sound.Sound` — **HUMAN DECISION 2026-09-03 (Q3/Q4):
   clean separation. When the psychopy backend is selected, PsychoPy drives
   EVERYTHING (visual, audio, responses via `psychopy.hardware.keyboard`);
   when it is not selected, nothing PsychoPy is used at all. No hybrid
   sounddevice fallback; `iohub` is deferred as a future option INSIDE the
   plugin, never a mixed channel in the main loop.**
6. **Logging**: every event writes the PsychoPy experiment log (CSV) AND a
   JSONL sidecar with wall-clock + clock timestamps — the dashboard bridge
   tails either.

## 5. Dashboard bridge

The dashboard plugin reads PsychoPy's live state two ways (both optional):
- **File tail** (zero deps): the dashboard tails the PsychoPy log CSV —
  stimulus onsets/offsets, RTs, block events appear on a "Presentation" strip
  of the experimenter screen.
- **ZMQ PUB** (richer, sub-ms): `bridge.py` publishes `{t, event, block_id,
  rt, ...}` events; dashboard subscribes. Fallback to file tail if ZMQ absent.

## 6. Verification (zero scanner risk)

1. **Plan-schema parity test**: the reference plans (from
   `repo_mirror`/recovered run metadata) execute identically through the
   PsychoPy backend's executor in a headless/dummy-window mode (`winType=None`
   or a small test window) — event order and durations asserted.
2. **Timing test**: stimulus onset jitter budget vs TR (target ≤ a few ms on
   the presentation machine; report the measured number, same discipline as
   the nitorch/E10 benchmarks).
3. **Swap test**: paper-state loop + `presentation_backend=psychopy` vs
   `pyglet` on the pipe simulator — loop timings unchanged (the backend is
   outside the loop).
4. **Replay demo for the human**: run the recovered presentation plans through
   the backend with a visible window (no scanner) and show the dashboard strip
   live via the harness rendering tools.

## 7. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Window/GPU contention with the loop on one machine | presentation is already its own process; monitor + GPU usage measured in rehearsal (verification §6.3) |
| Monitor/screen indexing across setups | `screen=` is config; documented in the on-site checklist |
| Timing regression vs Pyglet | timing test (§6.2) gates adoption |
| PsychoPy version drift | pin the extra (`psychopy>=2024.x`), CI test on the pinned version |
| Participant-display confusion | hard rule: dashboard/experimenter UI never on the presentation screen (checklist item) |

## 8. Milestones

- **P1 — contract parity**: executor + process wrapper implementing the
  repo_mirror plan/pipe schema; headless parity tests green.
- **P2 — full backend**: window/stimuli/audio/responses + CSV/JSONL logging.
- **P3 — dashboard bridge**: file-tail strip (and optional ZMQ).
- **P4 — rehearsal + docs**: swap test on the simulator, timing report, README,
  on-site checklist entries.

## 9. Resolved decisions (human, 2026-09-03)

- **Q1 — RESOLVED:** PsychoPy stays an **opt-in extension plugin**; the
  default backend is unchanged. Plugins are linked from the codebase README
  and the autoneuro docs/wiki (docs-hosting proposal to forge-publisher,
  board #55).
- **Q2 — RESOLVED (install target + portability):** installed on the
  **presentation Mac Mini**, and must work on any machine in theory
  (portable by design — no machine-specific paths/hardware assumptions in the
  plugin). **Version pin (owner proposal, pending the install):** pin a
  recent stable PsychoPy release (e.g. `psychopy==2025.1.*`, re-verified at
  install time on the Mac Mini) in the plugin's optional-dependency extra.
- **Q3 — RESOLVED:** clean separation — PsychoPy selected ⇒ PsychoPy drives
  visual + audio + responses; not selected ⇒ zero PsychoPy usage. No hybrid
  channels.
- **Q4 — RESOLVED:** `psychopy.hardware.keyboard` now; `iohub` is a future
  plugin-internal option only.
- **Q5 — RESOLVED:** **no schema extensions.** The human's point: per-task
  configs already carry what differs between tasks; `stim_duration` /
  `isi_duration` stay the same per experiment. The existing plan dicts
  (`stim_duration`, `isi_duration`, `duration`, `stimulus_data`) suffice;
  any future change rides the `scanner-original` diff task.
