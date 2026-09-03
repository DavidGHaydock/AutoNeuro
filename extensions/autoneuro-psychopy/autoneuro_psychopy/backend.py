"""backend.py — PsychoPyPresentationBackend contract (spec §3).

Implements the repo_mirror PresentationManager protocol so the main loop is
unchanged: presentation PLANS (lists of event dicts) come down a Pipe; status
and button feedback go up another. Event dict shape (reference:
original-work/autoneuro/repo_mirror/autoNeuro/presentation/presentation_manager.py):

    {"type": "stimulus"|"playing_audio"|"instructions"|"rest"|"done"|...,
     "stim_duration": float, "isi_duration": float, "duration": float,
     "stimulus_data": bytes|None}

PsychoPy specifics (spec §4): core.Clock per-event timing, participant-screen
Window, psychopy.hardware.keyboard responses, CSV + JSONL logging. P1 is the
headless parity executor (winType=None) so plan timing/order is testable
without a display.
"""

PLAN_EVENT_TYPES = ("stimulus", "playing_audio", "instructions", "rest", "done")


class PsychoPyPresentationBackend:
    """Executor for one presentation plan. P1: headless parity (timing/order)."""

    def __init__(self, send_feedback, win_kwargs=None, logger=None):
        self.send_feedback = send_feedback
        self.win_kwargs = win_kwargs or {"winType": None}  # headless by default (P1)
        self.logger = logger

    def execute(self, plan):
        """Run a plan event-by-event; emit feedback dicts per event/block.

        P1 scope: event-order + duration bookkeeping (no real stimuli yet).
        P2 replaces the no-op stimulus steps with PsychoPy Window/stimuli.
        """
        import time as _time
        if not isinstance(plan, list):
            raise ValueError("plan must be a list of event dicts")
        for i, event in enumerate(plan):
            if event.get("type") not in PLAN_EVENT_TYPES:
                raise ValueError(f"unknown event type: {event.get('type')}")
            # P2 hook: present the actual stimulus/audio/instructions here
            duration = float(event.get("duration")
                             or event.get("stim_duration") or 0.0)
            self.send_feedback({"event": i, "type": event.get("type"),
                                "duration": duration, "status": "running"})
            if duration > 0:
                _time.sleep(duration)  # P2: replace with core.Clock-gated wait
        self.send_feedback({"status": "block_completed"})
        return {"events": len(plan)}
