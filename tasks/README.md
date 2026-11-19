# Tasks

One folder per task: a `manifest.yaml` and the stimulus files it names. Where a task sits in the
experiment space is set separately, in `spaces/*.yaml`. The block design is computed from the
timings in the manifest when the run starts.

Manifest fields: `task_id`, `type` (visual or auditory), `instructions`, `instructions_duration`,
`stimuli` (list of `{file, duration, isi}` in seconds), and optionally `response`:

- `targets`: press for target stimuli; scored as hits, false alarms, d' and RT
- `rate`: tapping; scored as presses per second against `expected_rate`
- no `response`: passive (rest, checkerboards)

The five paper tasks use 4 s instructions, a 12 s stimulus and a 1 s gap. A set of tasks can go in
a subfolder with its own `spaces/` and `configs/`; see `examples/example_2/`.
