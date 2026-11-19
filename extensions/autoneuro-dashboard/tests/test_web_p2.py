# truth abuv owt
"""P2 tests: offline web UI endpoints + benchmark-engine record replay."""
import json
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from autoneuro_dashboard.web import serve, PAGE  # noqa: E402


def _run_server(directory):
    httpd, url = serve(directory, host="127.0.0.1", port=0)   # ephemeral port
    port = httpd.server_address[1]
    url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, url


def _get(url, path):
    try:
        with urllib.request.urlopen(url + path, timeout=10) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, ""


def test_page_serves_offline():
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        httpd, url = _run_server(d)
        try:
            status, body = _get(url, "/")
            assert status == 200
            assert "AutoNeuro dashboard" in body
            assert "cdn" not in body.lower()      # no external resources: offline-safe
            status, state = _get(url, "/state")
            assert status == 200
            assert json.loads(state)["blocks"] == 0
        finally:
            httpd.shutdown()


def test_serves_benchmark_records():
    import tempfile, os
    from autoNeuro.benchmark import BenchmarkEngine
    from autoNeuro.core.task_space import DiscreteTaskSpace
    ts = DiscreteTaskSpace(points=np.array([-1.0, -0.5, 0.0, 0.5, 1.0]),
                           task_ids=["fast_tap", "slow_tap", "rest",
                                     "low_opac_checker", "high_opac_checker"])
    with tempfile.TemporaryDirectory() as d:
        engine = BenchmarkEngine(ts, surface=lambda x: 1.5 - 1.2 * (x - 1.0) ** 2,
                                 noise_sd=0.1, strategy_names=["gp_ucb"], seeds=(0,),
                                 burn_in=5, record_dir=os.path.join(d, "runs"))
        records = engine.run(n_blocks=20)
        run_dir = records[0]["record_dir"]
        httpd, url = _run_server(run_dir)
        try:
            status, state = _get(url, "/state")
            assert status == 200
            st = json.loads(state)
            assert st["blocks"] == 20                # 5 burn-in + 15 adaptive
            status, recs = _get(url, "/records")
            loaded = json.loads(recs)
            assert len(loaded) == 20
            assert loaded[0]["selection_policy"] == "burn_in"
            assert "posterior_mean" in loaded[-1]
        finally:
            httpd.shutdown()


def test_unknown_path_404():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        httpd, url = _run_server(d)
        try:
            status, _ = _get(url, "/nope")
            assert status == 404
        finally:
            httpd.shutdown()


def test_qc_endpoint(tmp_path):
    import json as _json
    tele = tmp_path / "telemetry.jsonl"
    tele.write_text("\n".join(_json.dumps({"type": "volume_qc", "volume_idx": i,
                                           "fd": 0.1 + i * 0.05, "dvars": 0.2 + i * 0.01})
                              for i in range(5)))
    httpd, url = _run_server(tmp_path)
    try:
        # telemetry attached at serve() time
        httpd.shutdown()
    finally:
        pass
    httpd2, url2 = serve(str(tmp_path), host="127.0.0.1", port=0, telemetry=str(tele))
    port = httpd2.server_address[1]
    threading.Thread(target=httpd2.serve_forever, daemon=True).start()
    try:
        status, body = _get(f"http://127.0.0.1:{port}", "/qc")
        data = json.loads(body)
        assert status == 200
        assert data["thresholds"] == {"fd_mm": 0.5, "dvars_pct": 0.5}
        assert len(data["events"]) == 5
        assert abs(data["events"][-1]["fd"] - 0.3) < 1e-9
    finally:
        httpd2.shutdown()


def test_presentation_endpoint(tmp_path):
    import json as _json
    log = tmp_path / "presentation.jsonl"
    log.write_text("\n".join(_json.dumps(x) for x in [
        {"type": "stimulus", "wall_start": 1.0, "duration": 1.0},
        {"type": "response", "wall_start": 1.8, "key": "space", "rt": 0.8},
    ]))
    httpd, url = serve(str(tmp_path), host="127.0.0.1", port=0, presentation=str(log))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        status, body = _get(f"http://127.0.0.1:{port}", "/presentation")
        data = json.loads(body)
        assert status == 200
        assert data["n_events"] == 2 and data["n_responses"] == 1
    finally:
        httpd.shutdown()


def test_normalize_legacy_record():
    from autoneuro_dashboard.tailer import normalize_record
    legacy = {"acquisition": {"name": "UCB", "kappa": 18.0, "values": [1.0, 2.0]},
              "predictions": {"mu": [0.1, 0.2], "sigma": [0.5, 0.5]},
              "optimum": {"continuous_point": [-0.5], "discrete_task_id": "slow_tap"}}
    out = normalize_record(legacy)
    assert out["chosen_task_id"] == "slow_tap"
    assert out["selection_values"] == [1.0, 2.0]
    assert out["selection_policy"] == "UCB"
    assert out["posterior_mean"] == [0.1, 0.2]
    # the search-module schema passes through untouched
    modern = {"chosen_task_id": "rest", "selection_values": [3.0]}
    assert normalize_record(modern)["chosen_task_id"] == "rest"


def test_state_includes_policy_and_selection_ms(tmp_path):
    import json as _json, time as _time
    t0 = _time.time()
    for k in range(3):
        (tmp_path / f"agent_decision_block{k:04d}.json").write_text(_json.dumps({
            "chosen_task_id": "rest", "selection_values": [1.0, 2.0],
            "selection_policy": "ucb", "kappa": 5.0,
            "wall_clock": t0 + k * 0.05}))
    httpd, url = serve(str(tmp_path), host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        _, body = _get(f"http://127.0.0.1:{port}", "/state")
        st = json.loads(body)
        assert st["policy"] == "ucb" and st["kappa"] == 5.0
        assert st["text"] != "(no telemetry yet)"
    finally:
        httpd.shutdown()
