# truth abuv owt
"""Block-level outlier veto for the surrogate fit (roadmap A2.3, partial).

Motion spikes and other bad blocks must not skew the GP posterior. The robust-
likelihood path (t-likelihood surrogate) is deferred; this module delivers the
practical half of the item: a robust, dependency-free veto that screens the
observation history before the surrogate sees it.

Two screening rules, combinable:
- MAD veto: reject blocks whose metric value sits more than `k` median absolute
  deviations from the history median (robust to the very outliers it detects).
- QC veto: reject blocks whose per-volume QC verdict (from `processing.qc`) is
  "reject".
"""
import numpy as np


def mad_veto(y, k=3.0):
    """Boolean mask of inliers: |y - median(y)| <= k * 1.4826 * MAD."""
    y = np.asarray(y, float)
    if len(y) < 4:
        return np.ones(len(y), bool)
    med = np.median(y)
    mad = np.median(np.abs(y - med))
    scale = 1.4826 * mad
    if scale < 1e-12:
        return np.ones(len(y), bool)
    return np.abs(y - med) <= k * scale


def qc_veto(block_verdicts):
    """Boolean mask of blocks whose QC verdict is "accept" (or missing)."""
    return np.asarray([v != "reject" for v in block_verdicts], bool)


def veto_outliers(X, y, y_var=None, block_verdicts=None, k=3.0):
    """Apply the MAD veto (and the QC veto when verdicts are given) to the
    observation history; returns (X_kept, y_kept, y_var_kept, mask, report)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mask = mad_veto(y, k=k)
    if block_verdicts is not None:
        mask &= qc_veto(block_verdicts)
    y_var_kept = None if y_var is None else np.asarray(y_var, float)[mask]
    report = {"n_before": int(len(y)), "n_kept": int(mask.sum()),
              "vetoed": int((~mask).sum()), "k": float(k)}
    return X[mask], y[mask], y_var_kept, mask, report
