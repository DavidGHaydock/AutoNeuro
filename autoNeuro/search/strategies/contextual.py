"""Contextual GP over (task coordinate, block index) — roadmap A1.4.

The response surface may drift within a session (habituation, fatigue, learning).
This surrogate appends the block index as an extra input dimension with its own
length scale, so the Gaussian process can model the surface *at the current time*
instead of pooling over the whole session. The posterior is always evaluated at
``now'' (the next block index), keeping the SearchStrategy interface unchanged.
"""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

from .base import Posterior, SearchStrategy
from .gp import UCBPolicy, kappa_schedule


class TemporalGPBackend:
    """GP over [task coordinate, block index] with per-dimension length scales."""

    def __init__(self, nu=2.0, len_bounds=(0.1, 1.0), time_bounds=(0.01, 100.0),
                 time_weight=1.0, noise_init=0.1, fix_amplitude=True, random_state=0):
        self.nu = nu
        self.len_bounds = len_bounds
        self.time_bounds = time_bounds
        self.time_weight = time_weight
        self.noise_init = noise_init
        self.fix_amplitude = fix_amplitude
        self.random_state = random_state
        self.gpr = None
        self._t_now = 0.0

    def _kernel(self):
        mat = Matern(length_scale=[1.0, self.time_weight],
                     length_scale_bounds=[list(self.len_bounds), list(self.time_bounds)],
                     nu=self.nu)
        if self.fix_amplitude:
            return WhiteKernel(noise_level=self.noise_init) + ConstantKernel(1.0, constant_value_bounds="fixed") * mat
        return WhiteKernel(noise_level=self.noise_init) + ConstantKernel(1.0) * mat

    def fit(self, X, y, y_var=None):
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        t = np.arange(len(X), dtype=float).reshape(-1, 1)
        self._Xt = np.hstack([X, t])
        self._t_now = float(len(X))  # "now" = the next block index
        y = np.asarray(y, float)
        std = np.std(y)
        y_norm = y - np.mean(y) if std == 0 else (y - np.mean(y)) / std
        alpha = np.asarray(y_var, float) if y_var is not None else 1e-10
        self.gpr = GaussianProcessRegressor(kernel=self._kernel(), random_state=self.random_state,
                                            normalize_y=False, alpha=alpha)
        self.gpr.fit(self._Xt, y_norm)
        self._y_mean = float(np.mean(y))
        self._y_std = float(std) if std > 0 else 1.0

    def posterior(self, X_cand):
        X_cand = np.asarray(X_cand, float)
        if X_cand.ndim == 1:
            X_cand = X_cand.reshape(-1, 1)
        Xt = np.hstack([X_cand, np.full((len(X_cand), 1), self._t_now)])
        mu, sd = self.gpr.predict(Xt, return_std=True)
        return Posterior(mean=mu * self._y_std + self._y_mean, variance=(sd * self._y_std) ** 2)

    def state(self):
        return {"backend": "temporal_gp", "kernel": str(self.gpr.kernel_) if self.gpr else None,
                "t_now": self._t_now, "nu": self.nu}


class TemporalGPStrategy(SearchStrategy):
    """GP-UCB with a block-index input dimension (per-dimension length scales)."""

    name = "gp_temporal"

    def __init__(self, kappa_schedule="log", kappa0=50.0, nu=2.0,
                 len_bounds=(0.1, 1.0), time_bounds=(0.01, 100.0), time_weight=1.0,
                 noise_init=0.1, fix_amplitude=True, random_state=0, selection_policy="ucb"):
        backend = TemporalGPBackend(nu=nu, len_bounds=len_bounds, time_bounds=time_bounds,
                                    time_weight=time_weight, noise_init=noise_init,
                                    fix_amplitude=fix_amplitude, random_state=random_state)
        if selection_policy == "ucb":
            pol = UCBPolicy(schedule=kappa_schedule, kappa0=kappa0)
        elif selection_policy == "ei":
            from .policies import EIPolicy
            pol = EIPolicy()
        elif selection_policy == "thompson":
            from .policies import ThompsonPolicy
            pol = ThompsonPolicy()
        elif selection_policy == "bald":
            from .policies import BALDPolicy
            pol = BALDPolicy()
        elif selection_policy == "kg":
            from .policies import KnowledgeGradientPolicy
            pol = KnowledgeGradientPolicy()
        else:
            raise ValueError(selection_policy)
        super().__init__(backend, pol, name="gp_temporal")
        self.selection_policy_name = selection_policy
