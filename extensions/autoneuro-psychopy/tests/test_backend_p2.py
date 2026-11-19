# truth abuv owt
"""P2 tests: full-backend parity, responses, logging, all-channels-or-none."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from autoneuro_psychopy.backend import (  # noqa: E402
    PsychoPyPresentationBackend, HeadlessRuntime, PsychoPyRuntime, PLAN_EVENT_TYPES)


def _plan():
    return [
        {"type": "instructions", "duration": 0.5, "stimulus_data": b"get ready"},
        {"type": "stimulus", "duration": 1.0, "stimulus_data": b"checkerboard"},
        {"type": "rest", "duration": 0.3},
        {"type": "playing_audio", "duration": 0.4, "stimulus_data": b"beep"},
        {"type": "stimulus", "duration": 0.8, "stimulus_data": b"checkerboard"},
        {"type": "done", "duration": 0.0},
    ]


def test_plan_parity_order_and_durations():
    runtime = HeadlessRuntime()
    feedback = []
    backend = PsychoPyPresentationBackend(send_feedback=feedback.append, runtime=runtime)
    result = backend.execute(_plan())
    assert result == {"events": 6}
    events = [e for e in runtime.timeline if e["event"] not in ("open", "close")]
    assert [e["event"] for e in events] == [
        "instructions", "stimulus", "rest", "playing_audio", "stimulus"]
    assert [e["duration"] for e in events] == [0.5, 1.0, 0.3, 0.4, 0.8]
    kinds = [f.get("type") or f.get("status") for f in feedback]
    assert kinds == ["instructions", "stimulus", "rest", "playing_audio", "stimulus", "done",
                     "block_completed"]
    assert runtime.closed


def test_responses_flow_up_the_feedback_channel():
    runtime = HeadlessRuntime()
    runtime.script_response(at_t=0.8, key="space", rt=0.21)
    feedback = []
    backend = PsychoPyPresentationBackend(send_feedback=feedback.append, runtime=runtime)
    backend.execute([{"type": "stimulus", "duration": 1.0, "stimulus_data": b"x"}])
    resp = [f for f in feedback if f.get("type") == "response"]
    assert len(resp) == 1
    assert resp[0]["key"] == "space"
    assert abs(resp[0]["rt"] - 0.21) < 1e-9


def test_logging_writes_csv_and_jsonl(tmp_path):
    runtime = HeadlessRuntime()
    from autoneuro_psychopy.logging import ExperimentLogger
    logger = ExperimentLogger(tmp_path / "presentation.log")
    backend = PsychoPyPresentationBackend(send_feedback=lambda f: None,
                                          runtime=runtime, logger=logger)
    backend.execute(_plan())
    logger.close()
    csv_text = (tmp_path / "presentation.csv").read_text()
    assert "instructions" in csv_text and "stimulus" in csv_text
    lines = [json.loads(l) for l in (tmp_path / "presentation.jsonl").read_text().splitlines()]
    assert any(l["type"] == "stimulus" for l in lines)


def test_all_channels_or_none_raises_without_psychopy():
    with pytest.raises(ImportError, match="psychopy is not installed"):
        PsychoPyRuntime({"winType": None})


def test_unknown_event_type_rejected():
    backend = PsychoPyPresentationBackend(send_feedback=lambda f: None,
                                          runtime=HeadlessRuntime())
    with pytest.raises(ValueError, match="unknown event type"):
        backend.execute([{"type": "teleport", "duration": 1.0}])


def test_process_wrapper_contract():
    from autoneuro_psychopy.process import run_psychopy_presentation_process
    runtime = HeadlessRuntime()
    plan = _plan()

    class _Conn:
        def __init__(self, payload):
            self.payload = payload
            self.sent = []

        def recv(self):
            return self.payload

        def send(self, obj):
            self.sent.append(obj)

    cmd = _Conn(plan)
    status = _Conn(None)
    result = run_psychopy_presentation_process(cmd, status, runtime=runtime)
    assert status.sent[0] == {"status": "running"}
    assert status.sent[-1] == {"status": "block_completed"}
    assert result == {"events": 6}


def test_bridge_tails_presentation_log(tmp_path):
    import json as _json
    log = tmp_path / "presentation.jsonl"
    log.write_text("\n".join(_json.dumps(x) for x in [
        {"type": "instructions", "wall_start": 10.0, "duration": 0.5},
        {"type": "stimulus", "wall_start": 10.5, "duration": 1.0},
        {"type": "response", "wall_start": 11.2, "key": "space", "rt": 0.7},
        {"type": "done", "wall_start": 11.5, "duration": 0.0},
    ]))
    from autoneuro_psychopy.bridge import presentation_strip
    out = presentation_strip(str(log))
    assert out["n_events"] == 4
    assert out["n_responses"] == 1
    assert out["events"][1]["event"] == "stimulus"
    assert out["events"][2]["key"] == "space"


def test_timing_gate_headless():
    """The spec's §6.2 timing discipline, headless: every plan duration is
    passed through to the runtime exactly, and the status events report the
    same durations (the wall-clock onset-jitter gate runs on the Mac Mini,
    where a real display exists)."""
    from autoneuro_psychopy.backend import PsychoPyPresentationBackend, HeadlessRuntime
    runtime = HeadlessRuntime()
    feedback = []
    backend = PsychoPyPresentationBackend(send_feedback=feedback.append, runtime=runtime)
    plan = [
        {"type": "stimulus", "duration": 0.05, "stimulus_data": b"x"},
        {"type": "rest", "duration": 0.05},
    ]
    backend.execute(plan)
    events = [e for e in runtime.timeline if e["event"] not in ("open", "close")]
    assert [e["duration"] for e in events] == [0.05, 0.05]
    reported = [f["duration"] for f in feedback if "duration" in f]
    assert reported == [0.05, 0.05]
