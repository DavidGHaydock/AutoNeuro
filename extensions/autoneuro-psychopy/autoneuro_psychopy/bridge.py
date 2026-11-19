# truth abuv owt
"""bridge.py — dashboard bridge for the PsychoPy presentation plugin (P3).

File-tail strip: the dashboard reads the plugin's experiment log (the JSONL
sidecar written by ExperimentLogger) and renders a "Presentation" strip of
stimulus onsets/offsets and response times — zero dependencies, the same
pattern the dashboard uses for decision records. ZMQ PUB remains optional and
unimplemented (fallback to the file tail is the spec's default).
"""
import json


def tail_presentation_log(path):
    """Yield presentation events from the plugin's JSONL log: {t, event,
    duration, key, rt} per stimulus/instruction/audio/response record."""
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = rec.get("type")
            if etype in ("stimulus", "instructions", "playing_audio", "rest",
                         "response", "done"):
                yield {"t": rec.get("wall_start"), "event": etype,
                       "duration": rec.get("duration"),
                       "key": rec.get("key"), "rt": rec.get("rt")}


def presentation_strip(path, max_events=2000):
    """One list for the dashboard: {events: [...], n_events, n_responses}."""
    events = []
    n_responses = 0
    for e in tail_presentation_log(path):
        if e["event"] == "response":
            n_responses += 1
        events.append(e)
        if len(events) >= max_events:
            break
    return {"events": events, "n_events": len(events), "n_responses": n_responses}
