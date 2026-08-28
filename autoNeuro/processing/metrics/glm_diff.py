"""TwoRegionsGLMDiff - exact port of the online metric with direction as a parameter (B1)."""
import numpy as np
from scipy.stats import t as t_dist, norm
from numpy.linalg import lstsq


class TwoRegionsGLMDiff:
    name = "two_regions_glm_diff"

    def __init__(self, region_order="cminusf"):
        self.region_order = region_order

    def compute(self, data, design_matrix, meta=None):
        data = np.asarray(data, float)
        if data.shape[1] < 2:
            raise ValueError("requires >= 2 regions")
        ra, rb = (data[:, 0], data[:, 1]) if self.region_order == "cminusf" else (data[:, 1], data[:, 0])
        za, aa = self._z(ra, design_matrix)
        zb, ab = self._z(rb, design_matrix)
        return za - zb, None, {"z_a": za, "z_b": zb, "t_a": aa, "t_b": ab}

    @staticmethod
    def _z(y, X):
        X = np.asarray(X, float)
        betas, *_ = lstsq(X, y, rcond=None)
        resid = y - X @ betas
        df = len(y) - X.shape[1]
        sigma2 = np.sum(resid ** 2) / df
        cov = sigma2 * np.linalg.inv(X.T @ X)
        n_task = X.shape[1] - (1 + 2 + 6 + 2) if X.shape[1] > 11 else X.shape[1]
        ts = np.array([betas[i] / np.sqrt(cov[i, i]) for i in range(n_task)])
        zs = np.array([norm.ppf(t_dist.cdf(tv, df=df)) for tv in ts])
        return zs, ts
