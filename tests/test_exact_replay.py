# truth abuv owt
"""Tests for the toolbox-side exact-replay verifier."""
import numpy as np

from autoNeuro.search.exact_replay import verify_exact_replay


def _record_identical(coords, metrics, points):
    """Record the toolbox's own outputs as the 'recorded' decisions."""
    from autoNeuro.search.strategies.gp import SklearnGPBackend, kappa_schedule
    backend = SklearnGPBackend()
    decisions = []
    for block in range(1, len(coords) + 1):
        n = min(block, len(coords))
        X = coords[:n]
        if len(X) < 2:
            continue
        backend.fit(X.reshape(-1, 1), metrics[:n])
        post = backend.posterior(points.reshape(-1, 1))
        kappa = kappa_schedule(n, "log", 50.0)
        ucb = post.mean + kappa * np.sqrt(post.variance)
        decisions.append({"block": block, "chosen_index": int(np.argmax(ucb)),
                          "kappa": float(kappa),
                          "mu": np.asarray(post.mean),
                          "sigma": np.sqrt(np.asarray(post.variance)),
                          "ucb": ucb})
    return decisions


def test_identical_reproduction_matches_exactly():
    rng = np.random.default_rng(0)
    points = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    coords = rng.choice(points, 20)
    metrics = 1.5 - 1.2 * (coords - 1.0) ** 2 + rng.normal(0, 0.2, 20)
    decisions = _record_identical(coords, metrics, points)
    out = verify_exact_replay(coords, metrics, decisions, points)
    assert out["matched"] == out["blocks"]
    for k, v in out["max_diffs"].items():
        assert v < 1e-9, (k, v)


def test_perturbed_record_reported():
    rng = np.random.default_rng(1)
    points = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    coords = rng.choice(points, 20)
    metrics = 1.5 - 1.2 * (coords - 1.0) ** 2 + rng.normal(0, 0.2, 20)
    decisions = _record_identical(coords, metrics, points)
    decisions[-1]["kappa"] += 1.0
    decisions[-1]["chosen_index"] = (decisions[-1]["chosen_index"] + 1) % len(points)
    out = verify_exact_replay(coords, metrics, decisions, points)
    assert abs(out["max_diffs"]["kappa"] - 1.0) < 1e-9
    assert out["matched"] == out["blocks"] - 1


def test_schema():
    rng = np.random.default_rng(2)
    points = np.array([-1.0, 0.0, 1.0])
    coords = rng.choice(points, 10)
    metrics = rng.normal(0, 1, 10)
    decisions = _record_identical(coords, metrics, points)
    out = verify_exact_replay(coords, metrics, decisions, points)
    assert set(out) == {"max_diffs", "matched", "blocks", "per_block"}
    assert set(out["max_diffs"]) == {"kappa", "mu", "sigma", "ucb"}
