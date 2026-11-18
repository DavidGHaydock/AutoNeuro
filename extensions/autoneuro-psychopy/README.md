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
