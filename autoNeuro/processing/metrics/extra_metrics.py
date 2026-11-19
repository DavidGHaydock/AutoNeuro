# truth abuv owt
"""Metrics completing the paper's built-in suite (the seven-metric claim):

- PercentSignalChange — single-region percent signal change per block relative
  to a baseline window (first block by default).
- PairCorrelation — correlation between two regions' block time series.
- DyscoEntropy — von Neumann entropy of a region's within-block covariance
  (de Alteriis et al., 2025).
- WeightedSum — weighted sum over any combination of registered metrics.
"""
import numpy as np

from numpy.linalg import lstsq


def _block_indices(design_matrix):
    """(start, end) volume slices for each block: the union of the active spans
    of every task column, in start order (overlaps merged)."""
    X = np.asarray(design_matrix, float)
    n_task = X.shape[1] - (1 + 2 + 6 + 2) if X.shape[1] > 11 else X.shape[1]
    spans = []
    for b in range(n_task):
        active = X[:, b] > 1e-9
        starts = np.where(active & ~np.roll(active, 1))[0]
        ends = np.where(active & ~np.roll(active, -1))[0] + 1
        spans.extend((int(s), int(e)) for s, e in zip(starts, ends))
    if not spans:
        raise ValueError("no task blocks found in the design matrix")
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


class PercentSignalChange:
    name = "percent_signal_change"

    def __init__(self, region=0, baseline_block=0):
        self.region = int(region)
        self.baseline_block = int(baseline_block)

    def compute(self, data, design_matrix, meta=None):
        data = np.asarray(data, float)
        y = data[:, self.region]
        blocks = _block_indices(design_matrix)
        means = np.array([y[a:b].mean() for a, b in blocks])
        baseline = means[self.baseline_block]
        psc = (means - baseline) / abs(baseline) * 100.0
        return psc, None, {"block_means": means.tolist(), "baseline": float(baseline)}


class PairCorrelation:
    name = "pair_correlation"

    def compute(self, data, design_matrix, meta=None):
        data = np.asarray(data, float)
        if data.shape[1] < 2:
            raise ValueError("requires >= 2 regions")
        blocks = _block_indices(design_matrix)
        ra = np.array([data[a:b, 0].mean() for a, b in blocks])
        rb = np.array([data[a:b, 1].mean() for a, b in blocks])
        if len(ra) < 2 or np.std(ra) == 0 or np.std(rb) == 0:
            return 0.0, None, {}
        r = float(np.corrcoef(ra, rb)[0, 1])
        return r, None, {"block_means_a": ra.tolist(), "block_means_b": rb.tolist()}


class DyscoEntropy:
    """Von Neumann entropy of a region's within-block time series: the Shannon
    entropy of the eigenvalues of the trace-normalised delay-embedding
    autocorrelation matrix (the single-series form of DySCo-style entropy;
    white noise ~ log(k+1), ordered dynamics lower)."""

    name = "dysco_entropy"

    def __init__(self, region=0):
        self.region = int(region)

    def compute(self, data, design_matrix, meta=None):
        data = np.asarray(data, float)
        y = data[:, self.region]
        blocks = _block_indices(design_matrix)
        entropies = []
        for a, b in blocks:
            seg = y[a:b]
            if len(seg) < 4:
                entropies.append(0.0)
                continue
            seg = seg - seg.mean()
            k = min(4, len(seg) // 2)
            emb = np.column_stack([seg[i:len(seg) - k + i] for i in range(k + 1)])
            cov = emb.T @ emb / emb.shape[0]
            tr = np.trace(cov)
            if tr < 1e-12:
                entropies.append(0.0)
                continue
            eig = np.linalg.eigvalsh(cov / tr)
            eig = np.clip(eig, 1e-12, None)
            entropies.append(float(-np.sum(eig * np.log(eig))))
        return np.array(entropies), None, {}


class WeightedSum:
    """Weighted sum over any combination of metric objects (instances with a
    .compute(data, design_matrix, meta) call)."""

    name = "weighted_sum"

    def __init__(self, components):
        self.components = list(components)  # list of (metric_instance, weight)

    def compute(self, data, design_matrix, meta=None):
        total, aux = 0.0, {}
        for i, (metric, weight) in enumerate(self.components):
            value, _, metric_aux = metric.compute(data, design_matrix, meta)
            total += float(weight) * np.asarray(value, float)
            aux[f"component_{i}"] = float(weight) * np.asarray(value, float)
        return total, None, aux
