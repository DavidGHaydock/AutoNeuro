"""run_loop demo: wires strategies + metrics + task_space + stopping + saving on synthetic data,
proving the P1/P2 integrations end-to-end (no scanner, no external data)."""
import os
import sys
import time
import numpy as np

from autoNeuro.core.config import Config
from autoNeuro.core.task_space import DiscreteTaskSpace
from autoNeuro.search import SearchModule
from autoNeuro.processing.metrics import get_metric

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo_output")
os.makedirs(OUT, exist_ok=True)


def surface(x):
    return 1.5 - 1.2 * (x - 1.0) ** 2


def build_design(block_ids, n_vols, B, hrf_len=14):
    X = np.zeros((n_vols, B))
    pos = sorted(set(b for b in block_ids if b > 0))
    starts = {}
    for i, b in enumerate(block_ids):
        if b > 0 and b not in starts:
            starts[b] = i
    for b_idx, b in enumerate(pos):
        h = np.linspace(-0.5, 2.7, hrf_len)
        X[starts[b]:starts[b] + hrf_len, b_idx] = h
    return X


def main():
    cfg = Config()
    grid = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    ts = DiscreteTaskSpace(points=grid, task_ids=["fast_tap", "slow_tap", "rest",
                                                  "low_opac_checker", "high_opac_checker"])
    search_module = SearchModule(cfg)

    rng = np.random.default_rng(0)
    X = list(grid[rng.choice(len(grid), size=5, replace=False)])
    y = [surface(x) + rng.normal(0, 1.2) for x in X]
    # metric on synthetic data
    n_vols = 60
    block_ids = [0] * 5 + list(range(1, 6)) * 5 + [0]
    block_ids = block_ids[:n_vols]
    dm = build_design(block_ids, n_vols, 5)
    # parcel A responds positively to the task blocks, parcel B negatively -> non-trivial z-diff
    beta_a = np.r_[np.array([1.0, 2.0, -0.5, 0.5, 0.8]), np.zeros(dm.shape[1] - 5)]
    beta_b = np.r_[np.array([0.2, 0.1, 0.3, 0.4, 0.5]), np.zeros(dm.shape[1] - 5)]
    data = np.column_stack([dm @ beta_a + rng.normal(0, 2, n_vols),
                            dm @ beta_b + rng.normal(0, 2, n_vols)])
    metric = get_metric("two_regions_glm_diff", region_order="cminusf")
    mval, _, aux = metric.compute(data, dm)
    print("metric computed:", np.round(mval, 3))

    history = []
    # Optional telemetry (dashboard plan M2): env-gated, non-blocking emission only.
    telemetry = None
    if os.environ.get("AUTONEURO_TELEMETRY"):
        from autoNeuro.utils.telemetry import TelemetryEmitter
        telemetry = TelemetryEmitter(os.path.join(OUT, "telemetry.jsonl"))
    for t in range(12):
        t_start = time.perf_counter()
        task_id = search_module.select_next_task(X, y, ts, burn_in=t < 1, save_path=OUT)
        nxt = ts.to_coord(task_id)
        X.append(float(nxt[0]))
        y.append(surface(nxt[0]) + rng.normal(0, 1.2))
        history.append(float(nxt[0]))
        if telemetry is not None:
            telemetry.emit("block", {
                "block_idx": t + 1, "task": float(nxt[0]),
                "selection_ms": (time.perf_counter() - t_start) * 1000.0,
            })
        if search_module.should_stop(X, y, ts):
            print("stopping rule triggered at block", t + 1)
            break
    if telemetry is not None:
        telemetry.close()
    print("chosen trajectory (last 6):", np.round(history[-6:], 2))
    print("decisions saved to", OUT)
    return history


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
