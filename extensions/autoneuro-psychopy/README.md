# autoneuro-psychopy (extension plugin — fork: feat/psychopy-plugin)

Optional PsychoPy presentation backend implementing the repo_mirror
PresentationManager plan/pipe contract, per
`docs/psychopy-presentation-plugin-spec.md`. Config key
`presentation_backend: "pyglet" | "psychopy"`; the loop spawns the same
process contract either way.

Status: P2 complete — full backend (`backend.py`), process wrapper
(`process.py`, same pipe contract as the reference presentation manager),
experiment logging (`logging.py`, CSV + JSONL), and headless parity tests
(`tests/test_backend_p2.py`). Queue: P3 dashboard bridge → P4 rehearsal.
PsychoPy is an optional dependency (BSD-3); never imported by the loop.


## P4 — swap test + timing discipline

- Swap test: the main loop spawns the same pipe contract either way
  (`presentation_backend: "pyglet" | "psychopy"`); the plugin process target is
  `run_presentation_manager_process` with the reference signature. Rehearse
  headless with `HeadlessRuntime` (no display, no psychopy) before the first
  on-site swap.
- Timing: stimulus onset jitter is gated by the plan-execution timing test
  (`tests/test_backend_p2.py::test_timing_gate_headless`); report the measured
  number on the presentation Mac Mini before live use, same discipline as the
  nitorch/E10 benchmarks.
- On-site checklist: participant display on the presentation screen only;
  experimenter/dashboard never on that screen (spec §7, hard rule).
