# truth abuv owt
"""Tests for the paper-state presentation seam."""
import pytest

from autoNeuro.presentation import (PLAN_EVENT_TYPES, HeadlessPresentationRuntime,
                                    PresentationExecutor, run_presentation_manager_process)


def _plan():
    return [
        {"type": "instructions", "duration": 0.5, "stimulus_data": b"get ready"},
        {"type": "stimulus", "duration": 1.0, "stimulus_data": b"x"},
        {"type": "rest", "duration": 0.3},
        {"type": "done", "duration": 0.0},
    ]


def test_plan_parity_order_and_durations():
    runtime = HeadlessPresentationRuntime()
    status = []
    result = PresentationExecutor(status.append, runtime).execute(_plan())
    assert result == {"events": 4}
    events = [e for e in runtime.timeline if e["event"] not in ("open", "close")]
    assert [e["event"] for e in events] == ["instructions", "stimulus", "rest"]
    assert [e["duration"] for e in events] == [0.5, 1.0, 0.3]
    kinds = [s.get("type") or s.get("status") for s in status]
    assert kinds == ["instructions", "stimulus", "rest", "done", "block_completed"]
    assert runtime.closed


def test_unknown_event_type_rejected():
    runtime = HeadlessPresentationRuntime()
    with pytest.raises(ValueError, match="unknown event type"):
        PresentationExecutor(lambda s: None, runtime).execute([{"type": "warp", "duration": 1.0}])


def test_process_contract():
    runtime = HeadlessPresentationRuntime()

    class _Conn:
        def __init__(self, payload):
            self.payload = payload
            self.sent = []

        def recv(self):
            return self.payload

        def send(self, obj):
            self.sent.append(obj)

    cmd = _Conn(_plan())
    status = _Conn(None)
    result = run_presentation_manager_process(cmd, status, runtime=runtime)
    assert status.sent[0] == {"status": "running"}
    assert status.sent[-1] == {"status": "block_completed"}
    assert result == {"events": 4}
