# truth abuv owt
"""TwoRegionsGLMPrewhitened - the two-region GLM diff with AR(1) prewhitening.

Closes the paper's claim that "the toolbox now defaults to AR(1) prewhitening
for studies in which the metric magnitudes themselves are of interest". The
block-level OLS refit is replaced by Cochrane-Orcutt-style prewhitening: the
lag-1 autocorrelation rho is estimated from the OLS residuals of the history
in hand, and the design and data are quasi-differenced (y_t - rho*y_{t-1})
before the GLM is refit, so the z-scores are computed under approximately
white residuals. Under autocorrelated noise the resulting z-scores are
attenuated relative to OLS (the mechanism behind the paper's measured 0.62
attenuation). The sequential Kalman path is `two_regions_glm_kalman`.
"""
import numpy as np
from scipy.stats import t as t_dist, norm
from numpy.linalg import lstsq


class TwoRegionsGLMPrewhitened:
    name = "two_regions_glm_prewhitened"

    def __init__(self, region_order="cminusf", rho_bounds=(-0.99, 0.99)):
        self.region_order = region_order
        self.rho_bounds = tuple(rho_bounds)

    def compute(self, data, design_matrix, meta=None):
        data = np.asarray(data, float)
        if data.shape[1] < 2:
            raise ValueError("requires >= 2 regions")
        ra, rb = ((data[:, 0], data[:, 1]) if self.region_order == "cminusf"
                  else (data[:, 1], data[:, 0]))
        za, aux_a = self._prewhitened_z(ra, design_matrix)
        zb, aux_b = self._prewhitened_z(rb, design_matrix)
        return (za - zb, None,
                {"z_a": za, "z_b": zb, "rho_a": aux_a["rho"], "rho_b": aux_b["rho"]})

    @staticmethod
    def _n_task(X):
        return X.shape[1] - (1 + 2 + 6 + 2) if X.shape[1] > 11 else X.shape[1]

    def _ar1_rho(self, resid):
        if len(resid) < 4:
            return 0.0
        r = resid - resid.mean()
        denom = float(np.dot(r[:-1], r[:-1]))
        if denom < 1e-12:
            return 0.0
        return float(np.clip(np.dot(r[:-1], r[1:]) / denom, *self.rho_bounds))

    def _prewhitened_z(self, y, X):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        betas_ols, *_ = lstsq(X, y, rcond=None)
        resid = y - X @ betas_ols
        rho = self._ar1_rho(resid)
        yw = y[1:] - rho * y[:-1]
        Xw = X[1:] - rho * X[:-1]
        betas, *_ = lstsq(Xw, yw, rcond=None)
        resid_w = yw - Xw @ betas
        df = len(yw) - Xw.shape[1]
        sigma2 = max(float(np.sum(resid_w ** 2) / df), 1e-12)
        cov = sigma2 * np.linalg.inv(Xw.T @ Xw)
        n_task = self._n_task(X)
        ts = np.array([betas[i] / np.sqrt(max(cov[i, i], 1e-24)) for i in range(n_task)])
        zs = np.array([norm.ppf(t_dist.cdf(tv, df=df)) for tv in ts])
        return zs, {"rho": rho}
