# truth abuv owt
"""logging.py — experiment logging for the PsychoPy presentation plugin (P2).

DataHandler-style CSV (one row per presented event and per response) plus a
JSONL sidecar with wall-clock and presentation-clock timestamps, so the
dashboard bridge can tail either file (P3).
"""
import csv
import json
import time
from pathlib import Path

CSV_FIELDS = ["type", "wall_start", "wall_end", "duration", "key", "rt"]


class ExperimentLogger:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path = path.with_suffix(".csv")
        self.jsonl_path = path.with_suffix(".jsonl")
        self._csv_file = open(self.csv_path, "a", newline="")
        self._csv = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS)
        if self.csv_path.stat().st_size == 0:
            self._csv.writeheader()
        self._jsonl_file = open(self.jsonl_path, "a")
        self.n_events = 0

    def log(self, record):
        """Record one event or response (dict with at least a 'type')."""
        record = dict(record)
        record.setdefault("wall_start", time.time())
        row = {f: record.get(f, "") for f in CSV_FIELDS}
        self._csv.writerow(row)
        self._csv_file.flush()
        record = {k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v))
                  for k, v in record.items()}
        self._jsonl_file.write(json.dumps(record) + "\n")
        self._jsonl_file.flush()
        self.n_events += 1

    def close(self):
        self._csv_file.close()
        self._jsonl_file.close()
