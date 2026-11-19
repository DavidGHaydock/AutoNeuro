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
            assert st["blocks"] == 15                # post-burn-in decisions
            status, recs = _get(url, "/records")
            loaded = json.loads(recs)
            assert len(loaded) == 15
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
