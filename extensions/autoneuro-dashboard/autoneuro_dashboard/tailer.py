"""tailer.py — tail decision-record dirs / telemetry JSONL (spec §4)."""
import glob
import json
import os


def load_records(directory):
    """Read all decision_block*.json in a run directory (tolerate partials)."""
    records = []
    for path in sorted(glob.glob(os.path.join(directory, "agent_decision_block*.json"))):
        try:
            with open(path) as f:
                records.append(json.load(f))
        except json.JSONDecodeError:
            continue  # record still being written
    return records


def tail_jsonl(path):
    """Yield complete JSON lines from a TelemetryEmitter JSONL file."""
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
