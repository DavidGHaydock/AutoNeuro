# truth abuv owt
"""TwoRegionsGLMKalman - sequential AR(1)-noise Kalman estimator for the block-level
two-region contrast (roadmap A2.4; sequential fitting in the spirit of Roche et al.,
2004).

Where ``TwoRegionsGLMDiff`` refits the GLM with OLS over the history in hand at each
block, this metric fits the same GLM sequentially with a Kalman filter whose state is
the beta vector augmented with the current AR(1) innovation:

    y_t = x_t^T beta + e_t,   e_t = rho * e_{t-1} + eta_t,   eta_t ~ N(0, sigma2_eta).

The AR(1) coefficient and the innovation variance are estimated from the OLS
residuals of the history in hand at each block (the same per-block refit cadence as
the OLS metric), so the filter is the sequential analogue of AR(1) prewhitening.
Posterior z-scores are beta_hat / se under the Gaussian posterior, which correctly
deflates the variance inflation that OLS suffers under autocorrelated noise.
"""
import numpy as np
from numpy.linalg import lstsq


class TwoRegionsGLMKalman:
    name = "two_regions_glm_kalman"

    def __init__(self, region_order="cminusf", rho_bounds=(-0.99, 0.99)):
        self.region_order = region_order
        self.rho_bounds = tuple(rho_bounds)

    def compute(self, data, design_matrix, meta=None):
        data = np.asarray(data, float)
        if data.shape[1] < 2:
            raise ValueError("requires >= 2 regions")
        ra, rb = ((data[:, 0], data[:, 1]) if self.region_order == "cminusf"
                  else (data[:, 1], data[:, 0]))
        za, aux_a = self._kalman_z(ra, design_matrix)
        zb, aux_b = self._kalman_z(rb, design_matrix)
        return (za - zb, None,
                {"z_a": za, "z_b": zb, "rho_a": aux_a["rho"], "rho_b": aux_b["rho"]})

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _n_task(X):
        return X.shape[1] - (1 + 2 + 6 + 2) if X.shape[1] > 11 else X.shape[1]

    def _ar1_rho(self, resid):
        """Lag-1 autocorrelation of the OLS residuals, clipped to rho_bounds."""
        if len(resid) < 4:
            return 0.0
        r = resid - resid.mean()
        denom = float(np.dot(r[:-1], r[:-1]))
        if denom < 1e-12:
            return 0.0
        rho = float(np.dot(r[:-1], r[1:]) / denom)
        return float(np.clip(rho, *self.rho_bounds))

    def _kalman_z(self, y, X):
        """Block-level z-scores from the sequential AR(1)-noise Kalman GLM."""
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n = len(y)
        p = X.shape[1]

        # (1) OLS on the history in hand: initial betas + rho/sigma2 estimates
        betas_ols, *_ = lstsq(X, y, rcond=None)
        resid = y - X @ betas_ols
        rho = self._ar1_rho(resid)
        eta = resid[1:] - rho * resid[:-1]
        sigma2_eta = float(np.var(eta, ddof=1)) if len(eta) > 2 else 1.0
        sigma2_eta = max(sigma2_eta, 1e-9)

        # (2) Kalman filter over the augmented state s = [beta; e]
        F = np.zeros((p + 1, p + 1))
        F[:p, :p] = np.eye(p)
        F[p, p] = rho
        Q = np.zeros((p + 1, p + 1))
        Q[p, p] = sigma2_eta
        R = 1e-10  # measurement noise: the AR(1) channel carries the residual

        s = np.zeros(p + 1)
        s[:p] = betas_ols
        s[p] = resid[0] if n else 0.0
        P = np.eye(p + 1) * 1.0

        for t in range(n):
            H = np.zeros(p + 1)
            H[:p] = X[t]
            H[p] = 1.0
            s_pred = F @ s
            P_pred = F @ P @ F.T + Q
            zt = y[t] - H @ s_pred
            S = float(H @ P_pred @ H + R)
            K = P_pred @ H / S
            s = s_pred + K * zt
            P = (np.eye(p + 1) - np.outer(K, H)) @ P_pred

        # (3) z-scores: posterior beta / posterior se (Gaussian inference)
        n_task = self._n_task(X)
        beta = s[:n_task]
        se = np.sqrt(np.clip(np.diag(P)[:n_task], 1e-12, None))
        return beta / se, {"rho": rho, "sigma2_eta": sigma2_eta}
