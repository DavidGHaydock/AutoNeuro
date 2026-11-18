# truth abuv owt
"""backend.py — PsychoPyPresentationBackend (spec §3, P2 full backend).

Implements the repo_mirror PresentationManager protocol so the main loop is
unchanged: presentation PLANS (lists of event dicts) come down a Pipe; status
and button feedback go up another. Event dict shape (reference:
original-work/autoneuro/repo_mirror/autoNeuro/presentation/presentation_manager.py):

    {"type": "stimulus"|"playing_audio"|"instructions"|"rest"|"done"|...,
     "stim_duration": float, "isi_duration": float, "duration": float,
     "stimulus_data": bytes|None}

P2 (this revision): real presentation through an injectable runtime. The
PsychoPyRuntime drives visual + audio + responses through PsychoPy alone
(clean separation, Q3/Q4); the HeadlessRuntime presents nothing but records a
timeline with a virtual clock, so plan order, durations and responses are
fully testable without a display or the psychopy dependency.
"""
import time

PLAN_EVENT_TYPES = ("stimulus", "playing_audio", "instructions", "rest", "done")


class PresentationRuntime:
    """Interface the backend drives. Implementations: PsychoPyRuntime,
    HeadlessRuntime."""

    def open(self): ...
    def close(self): ...
    def show_instructions(self, text, duration_s): ...
    def show_stimulus(self, stimulus_data, duration_s): ...
    def play_audio(self, stimulus_data, duration_s): ...
    def rest(self, duration_s): ...
    def poll_responses(self): ...


class HeadlessRuntime(PresentationRuntime):
    """Dummy runtime for tests and rehearsals: records a timeline and advances a
    virtual clock; returns scripted responses when queued."""

    def __init__(self):
        self.timeline = []          # list of {"t": virtual_seconds, "event": ...}
        self.t = 0.0
        self.scripted = []          # list of (t_trigger, {"key":..., "rt":...})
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
        out, keep = [], []
        for trigger, resp in self.scripted:
            if self.t >= trigger:
                out.append(resp)
            else:
                keep.append((trigger, resp))
        self.scripted = keep
        return out

    def script_response(self, at_t, key, rt=0.0):
        self.scripted.append((at_t, {"key": key, "rt": rt}))


class PsychoPyRuntime(PresentationRuntime):
    """All-channels PsychoPy runtime (Q3/Q4): visual + audio + responses all
    through PsychoPy, or none of it. Imports psychopy lazily and raises a
    clear ImportError up front when it is missing (all-channels-or-none)."""

    def __init__(self, win_kwargs=None):
        try:
            from psychopy import visual, sound, core  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "PsychoPyPresentationBackend selected but psychopy is not installed; "
                "install the plugin extra (pip install -e .[psychopy]) or switch "
                "presentation_backend to the default.") from exc
        from psychopy import visual, core
        from psychopy.hardware import keyboard
        self._visual = visual
        self._core = core
        self._keyboard = keyboard
        self.win_kwargs = dict(win_kwargs or {})
        self.win = None
        self.clock = core.Clock()
        self.kb = None

    def open(self):
        self.win = self._visual.Window(**self.win_kwargs)
        self.kb = self._keyboard.Keyboard()

    def close(self):
        if self.win is not None:
            self.win.close()
            self.win = None

    def _text_stim(self, text):
        return self._visual.TextStim(self.win, text=str(text))

    def _image_stim(self, stimulus_data):
        import tempfile
        from pathlib import Path
        try:
            text = stimulus_data.decode("utf-8")
            return self._text_stim(text)
        except (AttributeError, UnicodeDecodeError):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(stimulus_data)
                path = tmp.name
            return self._visual.ImageStim(self.win, image=str(Path(path)))

    def _wait(self, duration_s):
        end = self.clock.getTime() + duration_s
        while self.clock.getTime() < end:
            self.win.flip()

    def show_instructions(self, text, duration_s):
        stim = self._text_stim(text)
        end = self.clock.getTime() + duration_s
        while self.clock.getTime() < end:
            stim.draw()
            self.win.flip()

    def show_stimulus(self, stimulus_data, duration_s):
        stim = self._image_stim(stimulus_data)
        end = self.clock.getTime() + duration_s
        while self.clock.getTime() < end:
            stim.draw()
            self.win.flip()

    def play_audio(self, stimulus_data, duration_s):
        from psychopy import sound
        import tempfile
        from pathlib import Path
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(stimulus_data)
            path = tmp.name
        snd = sound.Sound(str(Path(path)))
        snd.play()
        self._wait(duration_s)
        snd.stop()

    def rest(self, duration_s):
        self._wait(duration_s)

    def poll_responses(self):
        if self.kb is None:
            return []
        events = self.kb.getKeys(timeStamped=self.clock, clear=True)
        return [{"key": e.name, "rt": float(e.rt)} for e in events]


class PsychoPyPresentationBackend:
    """Executor for one presentation plan; runtime-injected for testability."""

    def __init__(self, send_feedback, win_kwargs=None, runtime=None, logger=None):
        self.send_feedback = send_feedback
        self.win_kwargs = win_kwargs or {"winType": None}
        self.runtime = runtime if runtime is not None else PsychoPyRuntime(self.win_kwargs)
        self.logger = logger

    def _log(self, record):
        if self.logger is not None:
            self.logger.log(record)

    def _present(self, event):
        """Present one plan event for its duration; returns the duration."""
        duration = float(event.get("duration") or event.get("stim_duration") or 0.0)
        etype = event.get("type")
        start = time.time()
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
            self.send_feedback(resp)
            self._log({"type": "response", **resp})
        self._log({"type": etype, "duration": duration,
                   "wall_start": start, "wall_end": time.time()})
        return duration

    def execute(self, plan):
        """Run a plan event-by-event; emit feedback dicts per event/block."""
        if not isinstance(plan, list):
            raise ValueError("plan must be a list of event dicts")
        self.runtime.open()
        for i, event in enumerate(plan):
            if event.get("type") not in PLAN_EVENT_TYPES:
                self.runtime.close()
                raise ValueError(f"unknown event type: {event.get('type')}")
            duration = self._present(event)
            self.send_feedback({"event": i, "type": event.get("type"),
                                "duration": duration, "status": "running"})
        self.runtime.close()
        self.send_feedback({"status": "block_completed"})
        return {"events": len(plan)}
