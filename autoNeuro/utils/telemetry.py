"""TelemetryEmitter — non-blocking loop-to-dashboard event stream (dashboard plan M2).

Design contract (docs/dashboard-plan.md): the real-time loop ONLY emits; the
dashboard renders in a separate process. To guarantee that, `emit()` is
non-blocking: it appends to a bounded in-memory deque (drop-oldest when the
consumer lags) and returns immediately — the JSONL file write happens on a
background writer thread, so disk I/O can never stall the loop. Budget:
p99 emit < 200 µs (enforced by tests/test_telemetry_overhead.py).
"""
import json
import threading
import time
from collections import deque


class TelemetryEmitter:
    """Non-blocking event stream: loop -> bounded queue -> JSONL file.

    Parameters
    ----------
    path : str or None
        JSONL file to append events to (None = in-memory only).
    maxlen : int
        Queue capacity; when full, the oldest event is dropped (telemetry
        degrades, the experiment never does).
    """

    def __init__(self, path=None, maxlen=1024):
        self.path = path
        self._queue = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._writer = None
        self._drops = 0
        self._file = None
        if path is not None:
            self._file = open(path, "a")  # O_APPEND; one line per event
            self._writer = threading.Thread(target=self._drain, daemon=True,
                                            name="telemetry-writer")
            self._writer.start()

    def emit(self, event_type, payload):
        """Non-blocking publish. Returns True if enqueued, False if dropped."""
        with self._lock:
            if len(self._queue) >= self._queue.maxlen:
                self._queue.popleft()  # drop-oldest
                self._drops += 1
            self._queue.append({"t": time.time(), "type": event_type, **payload})
        self._wake.set()
        return True

    def _drain(self):
        while True:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            batch = []
            with self._lock:
                while self._queue:
                    batch.append(self._queue.popleft())
            for event in batch:
                self._file.write(json.dumps(event) + "\n")
            if batch:
                self._file.flush()

    def close(self):
        if self._file is not None:
            self._drain_once()
            self._file.close()
            self._file = None

    def _drain_once(self):
        with self._lock:
            batch = list(self._queue)
            self._queue.clear()
        for event in batch:
            if self._file is not None:
                self._file.write(json.dumps(event) + "\n")
        if self._file is not None:
            self._file.flush()

    @property
    def drops(self):
        return self._drops
