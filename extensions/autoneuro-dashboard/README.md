# autoneuro-dashboard (extension plugin — fork: feat/dashboard-plugin)

Live experimenter dashboard for AutoNeuro, per
`docs/dashboard-extension-plugin-spec.md`. Consumer-only: the loop emits
(`TelemetryEmitter`, M2 done), this process renders. Optional install; never
imported by the loop.

Status: P2 complete — offline web UI (`web.py`, stdlib server + vanilla
SVG single page: state strip, trajectory / selection / posterior panels,
replay controls; zero external resources, works offline). Queue: P3
per-volume QC panels → P4 rehearsal + docs. See the spec for the full design and gates.


## Run offline

    python -m autoneuro_dashboard --replay <run_dir> --port 8055

then open http://127.0.0.1:8055 in a browser. `<run_dir>` holds
`agent_decision_block*.json` records — produced by the search module in a
session, or by the offline benchmark engine:

    from autoNeuro.benchmark import BenchmarkEngine
    engine = BenchmarkEngine(task_space, surface=..., record_dir="runs")
    engine.run(n_blocks=30)      # writes runs/<strategy>_seed<k>/agent_decision_block*.json


## Rehearsal checklist (P4)

Before a session, run the offline rehearsal:

    python scripts/offline_demo.py --blocks 30
    python -m autoneuro_dashboard --replay data/offline-demo/gp_ucb_seed0 \
        --telemetry data/offline-demo/telemetry.jsonl

- [ ] page loads offline (no network): state strip + 5 panels render
- [ ] replay controls work (play/pause/step/speed/block slider)
- [ ] QC panel shows the FD/DVARS traces with the 0.5 thresholds
- [ ] loop timings unaffected (dashboard is a separate process; the loop only emits)

Degradation ladder (spec §5): if a panel is slow, drop to figures-every-Nth,
then text-only, then paused — the telemetry JSONL remains complete for replay.
