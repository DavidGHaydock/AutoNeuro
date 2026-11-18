# truth abuv owt
"""Cross-subject consistency review (roadmap B6, offline).

Leave-one-subject-out transfer check of the surrogate: for each subject, fit the
GP on every other subject's (task-coordinate, metric) records and score the
held-out subject's per-task means against the transferred prediction. Also
summarises drift across runs. Uses the same sklearn surrogate as the online
search, so the review speaks about the tool the loop actually runs.

Input: records as a list of per-block dicts or arrays (subject, coordinate,
metric). Output: one dict per fold with the transfer correlation, RMSE, and the
per-subject means, plus an overall summary.
"""
import numpy as np

from .strategies.gp import SklearnGPBackend


def _fit_and_score(X, y, X_query):
    """Fit the surrogate on (X, y), predict at X_query; returns predictions."""
    backend = SklearnGPBackend()
    backend.fit(np.asarray(X, float).reshape(-1, 1), np.asarray(y, float))
    post = backend.posterior(np.asarray(X_query, float).reshape(-1, 1))
    return np.asarray(post.mean, float)


def leave_one_subject_out(subjects, coords, metrics, task_set):
    """LSO transfer check over subjects.

    subjects: (n,) subject labels; coords: (n,) task coordinates; metrics: (n,)
    metric values; task_set: the candidate coordinates. Returns a dict with
    folds and an overall summary (mean correlation, mean RMSE)."""
    subjects = np.asarray(subjects)
    coords = np.asarray(coords, float)
    metrics = np.asarray(metrics, float)
    task_set = np.asarray(task_set, float)
    folds = {}
    for subj in np.unique(subjects):
        mask = subjects == subj
        other = ~mask
        pred = _fit_and_score(coords[other], metrics[other], task_set)
        held_mean = np.array([metrics[mask][coords[mask] == t].mean()
                              for t in task_set])
        mask_t = ~np.isnan(held_mean)
        if mask_t.sum() < 2:
            folds[str(subj)] = {"n_blocks": int(mask.sum()), "corr": np.nan, "rmse": np.nan}
            continue
        corr = float(np.corrcoef(pred[mask_t], held_mean[mask_t])[0, 1])
        rmse = float(np.sqrt(np.mean((pred[mask_t] - held_mean[mask_t]) ** 2)))
        folds[str(subj)] = {"n_blocks": int(mask.sum()), "corr": corr, "rmse": rmse}
    corrs = [f["corr"] for f in folds.values() if not np.isnan(f["corr"])]
    rmses = [f["rmse"] for f in folds.values() if not np.isnan(f["rmse"])]
    summary = {
        "n_subjects": int(len(np.unique(subjects))),
        "mean_corr": float(np.mean(corrs)) if corrs else np.nan,
        "mean_rmse": float(np.mean(rmses)) if rmses else np.nan,
    }
    return {"folds": folds, "summary": summary}


def run_drift(coords, metrics):
    """Per-run drift summary: correlation of the metric with the block index and
    the linear trend slope (the stream-level complement of the B4 monitor)."""
    coords = np.asarray(coords, float)
    metrics = np.asarray(metrics, float)
    t = np.arange(len(metrics), dtype=float)
    slope, intercept = np.polyfit(t, metrics, 1)
    trend = float(slope)
    corr = float(np.corrcoef(t, metrics)[0, 1]) if len(metrics) > 2 and np.std(metrics) > 0 else 0.0
    return {"n_blocks": int(len(metrics)), "trend_slope": trend, "time_corr": corr}
