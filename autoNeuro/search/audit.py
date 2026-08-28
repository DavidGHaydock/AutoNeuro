"""Session-end audit report — roadmap B5.

A machine-readable review of a run: per-task visit statistics, posterior-mean map,
Monte-Carlo argmax probabilities over the task space, identification confidence
(max argmax probability) and top-two gap, plus the calibration review (B3).
Call after the final `select_next_task` (the strategy's backend is refit on the full
history internally, so the report is self-contained). JSON via `write_audit_report`.
"""
import json
import os

import numpy as np

from .strategies.base import Posterior
from .calibration import calibration_summary


def audit_session(X, y, task_space, strategy, n_samples=2000, seed=0):
    """Return the audit dict for one session."""
    points = np.asarray(task_space.points, float).reshape(len(task_space.points), -1)
    Xa = np.asarray(X, float)
    if Xa.ndim == 1:
        Xa = Xa.reshape(-1, 1)
    ya = np.asarray(y, float)
    idx = np.argmin(((Xa[:, None, :] - points[None, :, :]) ** 2).sum(-1), axis=1) if len(Xa) else np.zeros(0, int)

    per_task = []
    for i in range(len(points)):
        mask = idx == i
        per_task.append({
            "task_id": task_space.task_ids[i],
            "coordinate": points[i].tolist(),
            "n_visits": int(mask.sum()),
            "mean_metric": float(np.mean(ya[mask])) if mask.any() else None,
        })

    report = {"n_observations": int(len(ya)), "per_task": per_task}

    backend = getattr(strategy, "backend", None)
    if backend is not None:
        try:
            backend.fit(Xa, ya)
            bpost = backend.posterior(points)
            post = Posterior(mean=np.asarray(bpost.mean, float),
                             variance=np.asarray(bpost.variance, float))
            rng = np.random.default_rng(seed)
            samples = post.sample(n_samples, rng=rng)
            counts = np.bincount(np.argmax(samples, axis=1), minlength=len(points))
            probs = counts / n_samples
            order = np.argsort(-probs)
            report["top_task"] = task_space.task_ids[int(order[0])]
            report["identification_confidence"] = float(probs[order[0]])
            report["top_two_gap"] = float(probs[order[0]] - probs[order[1]]) if len(order) > 1 else 1.0
            report["argmax_probabilities"] = {
                task_space.task_ids[i]: float(probs[i]) for i in range(len(points))
            }
            report["posterior_mean"] = {
                task_space.task_ids[i]: float(post.mean[i]) for i in range(len(points))
            }
        except Exception:
            pass  # surrogate-free strategies: posterior section omitted

    report["calibration"] = calibration_summary(Xa, ya, strategy)
    return report


def write_audit_report(report, folder):
    """Write the audit dict to <folder>/audit_report.json; returns the path."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "audit_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    return path
