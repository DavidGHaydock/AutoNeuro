"""tailer.py — tail decision-record dirs / telemetry JSONL (spec §4)."""
import glob
import json
import os


def _maybe_loads(v):
    """The legacy records store some dicts as JSON strings."""
    if isinstance(v, str) and v.strip().startswith("{"):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def normalize_record(r):
    """Map both record schemas to the dashboard's field names: the search
    module's records and the scanner-original legacy records
    ({acquisition, predictions, optimum}, string-encoded or dicts)."""
    out = {k: _maybe_loads(v) for k, v in r.items()}
    if "chosen_task_id" not in out and isinstance(out.get("optimum"), dict):
        out["chosen_task_id"] = out["optimum"].get("discrete_task_id")
        out["chosen_point"] = out["optimum"].get("continuous_point")
    if "selection_values" not in out and isinstance(out.get("acquisition"), dict):
        out["selection_values"] = out["acquisition"].get("values")
        out["selection_policy"] = out["acquisition"].get("name")
        out["kappa"] = out["acquisition"].get("kappa")
    if "posterior_mean" not in out and isinstance(out.get("predictions"), dict):
        out["posterior_mean"] = out["predictions"].get("mu")
        if out["predictions"].get("sigma") is not None:
            out["posterior_std"] = out["predictions"].get("sigma")
    return out


def load_records(directory):
    """Read all decision_block*.json in a run directory (tolerate partials)."""
    records = []
    for path in sorted(glob.glob(os.path.join(directory, "agent_decision_block*.json"))):
        try:
            with open(path) as f:
                records.append(normalize_record(json.load(f)))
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
