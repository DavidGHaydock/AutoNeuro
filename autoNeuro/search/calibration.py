"""Surrogate calibration review — roadmap B3.

Checks whether the surrogate's predictive uncertainty matches its actual errors, using
a *chronological holdout* (fit on the first blocks, evaluate on the last blocks) —
the same direction the search module predicts in. This flags the classic failure
modes: overconfident posteriors (interval coverage far below nominal) and degenerate
fits (zero predictive uncertainty while the data vary). The summary is attached to
every decision record, so a run can be audited without extra machinery.
"""
import numpy as np


def calibration_summary(X, y, strategy, holdout_frac=0.25, min_train=5, min_holdout=3):
    """Return a calibration dict, or None when there is no surrogate or not enough data.

    Keys: n_observations, n_train, n_holdout, holdout (bool), coverage_68,
    coverage_95 (fraction of holdout |z| <= 1 / 1.96, z = (y - mu)/sd),
    mean_abs_z, posterior_sd_at_holdout, data_sd, degeneracy_flag,
    miscalibration_flag (coverage_95 < 0.8).
    """
    backend = getattr(strategy, "backend", None)
    if backend is None:
        return None
    try:
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = np.asarray(y, float)
        n = len(y)
        n_train = max(min_train, int(n * (1.0 - holdout_frac)))
        n_holdout = n - n_train
        if n_holdout < min_holdout or n_train < min_train:
            return None
        backend.fit(X[:n_train], y[:n_train])
        post = backend.posterior(X[n_train:])
        mu = np.asarray(post.mean, float)
        sd = np.sqrt(np.clip(np.asarray(post.variance, float), 0, None))
        y_ho = y[n_train:]
        data_sd = float(np.std(y_ho))
        posterior_sd_at_holdout = float(np.mean(sd)) if len(sd) else None
        if np.any(sd <= 1e-9):
            degeneracy = data_sd > 1e-6
            return {
                "n_observations": int(n), "n_train": int(n_train), "n_holdout": int(n_holdout),
                "holdout": True, "coverage_68": None, "coverage_95": None, "mean_abs_z": None,
                "posterior_sd_at_holdout": posterior_sd_at_holdout, "data_sd": data_sd,
                "degeneracy_flag": bool(degeneracy), "miscalibration_flag": bool(degeneracy),
            }
        z = (y_ho - mu) / sd
        cov68 = float(np.mean(np.abs(z) <= 1.0))
        cov95 = float(np.mean(np.abs(z) <= 1.96))
        return {
            "n_observations": int(n), "n_train": int(n_train), "n_holdout": int(n_holdout),
            "holdout": True, "coverage_68": cov68, "coverage_95": cov95,
            "mean_abs_z": float(np.mean(np.abs(z))),
            "posterior_sd_at_holdout": posterior_sd_at_holdout, "data_sd": data_sd,
            "degeneracy_flag": False, "miscalibration_flag": bool(cov95 < 0.8),
        }
    except Exception:
        return None
