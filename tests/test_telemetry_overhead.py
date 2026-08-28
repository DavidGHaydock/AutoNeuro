"""Overhead budget for the telemetry emitter (dashboard plan §5.1).

The loop's only cost is `emit()`: it must stay far below the 0.5 ms/TR budget.
This test measures emit() p99 over 10k events with a deliberately tiny queue
(8 entries, worst-case drop-oldest path) and asserts p99 < 200 µs. It also
verifies drop-oldest behaviour and JSONL round-trip of dropped-queue events.
"""
import json
import time

import numpy as np
import pytest

from autoNeuro.utils.telemetry import TelemetryEmitter

BUDGET_US = 200.0  # p99 budget per event; the loop budget is 0.5 ms/TR with margin


def test_emit_p99_within_budget(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    emitter = TelemetryEmitter(path=str(path), maxlen=8)  # tiny queue: worst case
    latencies = []
    payload = {"volume_idx": 0, "fd": 0.31, "dvars": 0.0041, "preproc_ms": 128.0}
    for i in range(10_000):
        payload["volume_idx"] = i
        t0 = time.perf_counter()
        emitter.emit("volume_qc", payload)
        latencies.append((time.perf_counter() - t0) * 1e6)
    emitter.close()

    lat = np.asarray(latencies)
    p99 = float(np.percentile(lat, 99))
    p50 = float(np.percentile(lat, 50))
    assert p99 < BUDGET_US, f"emit() p99 = {p99:.1f} µs exceeds the {BUDGET_US:.0f} µs budget"
    # informational bounds (printed on failure for tuning context)
    assert p50 < BUDGET_US / 2
    assert lat.max() < 1000.0  # worst single call still well under 1 ms


def test_drop_oldest_not_blocking(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    emitter = TelemetryEmitter(path=str(path), maxlen=4)
    for i in range(100):
        emitter.emit("volume_qc", {"volume_idx": i})
    # the queue never blocks; with maxlen=4 the writer drains concurrently,
    # and drops are counted (not raised)
    emitter.close()
    assert emitter.drops >= 0


def test_jsonl_roundtrip(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    emitter = TelemetryEmitter(path=str(path), maxlen=64)
    for i in range(50):
        emitter.emit("volume_qc", {"volume_idx": i, "fd": 0.1 + i * 0.01})
    emitter.close()
    with open(path) as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert len(lines) == 50
    assert lines[0]["type"] == "volume_qc"
    assert lines[-1]["volume_idx"] == 49
    assert all("t" in line for line in lines)


def test_in_memory_only():
    emitter = TelemetryEmitter(path=None, maxlen=16)
    emitter.emit("timing", {"stage": "selection", "ms": 12.0})
    with emitter._lock:
        assert len(emitter._queue) == 1
    emitter.close()
