# autoneuro-psychopy (extension plugin — fork: feat/psychopy-plugin)

Optional PsychoPy presentation backend implementing the repo_mirror
PresentationManager plan/pipe contract, per
`docs/psychopy-presentation-plugin-spec.md`. Config key
`presentation_backend: "pyglet" | "psychopy"`; the loop spawns the same
process contract either way.

Status: skeleton (contract documented in backend.py). Queue: P1 parity
executor + tests → P2 full backend → P3 dashboard bridge → P4 rehearsal.
PsychoPy is an optional dependency (BSD-3); never imported by the loop.
