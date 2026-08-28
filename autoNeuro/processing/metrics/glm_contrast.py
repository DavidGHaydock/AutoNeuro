"""GLMContrast - generic region-weighted GLM metric."""
import numpy as np
from scipy.stats import t as t_dist, norm
from numpy.linalg import lstsq


class GLMContrast:
    name = "glm_contrast"

    def __init__(self, region_weights=None):
        self.region_weights = region_weights

    def compute(self, data, design_matrix, meta=None):
        X = np.asarray(design_matrix, float)
        n_task = X.shape[1] - (1 + 2 + 6 + 2) if X.shape[1] > 11 else X.shape[1]
        data = np.asarray(data, float)
        w = self.region_weights if self.region_weights is not None else np.array([1.0, -1.0])
        zpr = []
        for col in range(data.shape[1]):
            betas, *_ = lstsq(X, data[:, col], rcond=None)
            resid = data[:, col] - X @ betas
            df = len(data[:, col]) - X.shape[1]
            sigma2 = np.sum(resid ** 2) / df
            cov = sigma2 * np.linalg.inv(X.T @ X)
            ts = np.array([betas[b] / np.sqrt(cov[b, b]) for b in range(n_task)])
            zpr.append(np.array([norm.ppf(t_dist.cdf(tv, df=df)) for tv in ts]))
        zpr = np.array(zpr)
        return np.asarray(w, float)[:len(zpr)] @ zpr, None, {"z_per_region": zpr}
