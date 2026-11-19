# truth abuv owt
"""Presentation plan executor + process entry point (reference pipe contract)."""
import time

PLAN_EVENT_TYPES = ("stimulus", "playing_audio", "instructions", "rest", "done")


class HeadlessPresentationRuntime:
    """Default runtime: presents nothing but advances a virtual clock and
    records the timeline (loop integration and tests run without a display)."""

    def __init__(self):
        self.timeline = []
        self.t = 0.0
        self.closed = False

    def _advance(self, label, duration_s):
        self.timeline.append({"t": self.t, "event": label, "duration": duration_s})
        self.t += duration_s

    def open(self):
        self._advance("open", 0.0)

    def close(self):
        self.closed = True
        self._advance("close", 0.0)

    def show_instructions(self, text, duration_s):
        self._advance("instructions", duration_s)

    def show_stimulus(self, stimulus_data, duration_s):
        self._advance("stimulus", duration_s)

    def play_audio(self, stimulus_data, duration_s):
        self._advance("playing_audio", duration_s)

    def rest(self, duration_s):
        self._advance("rest", duration_s)

    def poll_responses(self):
        return []


class PresentationExecutor:
    """Executes one presentation plan against a runtime, emitting the status
    events the main loop expects (per-event running + block_completed)."""

    def __init__(self, send_status, runtime=None):
        self.send_status = send_status
        self.runtime = runtime if runtime is not None else HeadlessPresentationRuntime()

    def execute(self, plan):
        if not isinstance(plan, list):
            raise ValueError("plan must be a list of event dicts")
        self.runtime.open()
        for i, event in enumerate(plan):
            if event.get("type") not in PLAN_EVENT_TYPES:
                self.runtime.close()
                raise ValueError(f"unknown event type: {event.get('type')}")
            duration = float(event.get("duration") or event.get("stim_duration") or 0.0)
            etype = event.get("type")
            if etype == "instructions":
                self.runtime.show_instructions(event.get("stimulus_data") or "", duration)
            elif etype == "stimulus":
                self.runtime.show_stimulus(event.get("stimulus_data"), duration)
            elif etype == "playing_audio":
                self.runtime.play_audio(event.get("stimulus_data"), duration)
            elif etype == "rest":
                self.runtime.rest(duration)
            elif etype == "done":
                self.runtime.close()
            for resp in self.runtime.poll_responses():
                resp.update({"type": "response"})
                self.send_status(resp)
            self.send_status({"event": i, "type": etype, "duration": duration,
                              "status": "running"})
        self.runtime.close()
        self.send_status({"status": "block_completed"})
        return {"events": len(plan)}


def run_presentation_manager_process(cmd_conn, status_conn, window_size=None, log_queue=None,
                                     runtime=None):
    """Process entry point with the reference contract (cmd_conn recv plan,
    status_conn send feedback). `runtime` injection is for tests and for
    pluggable backends (e.g. the autoneuro-psychopy plugin)."""
    plan = cmd_conn.recv()
    executor = PresentationExecutor(send_status=status_conn.send, runtime=runtime)
    status_conn.send({"status": "running"})
    return executor.execute(plan)
