"""Sklearn GP surrogate backend + GPUCBStrategy (back-compatible with the Phase-4 API)."""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

from .base import Posterior, SearchStrategy
from .botorch import FixedNoiseGPBackend


def intended_kernel(nu=2.0, len_bounds=(0.1, 1.0), noise_init=0.1, fix_amplitude=True):
    mat = Matern(length_scale=1.0, length_scale_bounds=len_bounds, nu=nu)
    if fix_amplitude:
        return WhiteKernel(noise_level=noise_init) + ConstantKernel(1.0, constant_value_bounds="fixed") * mat
    return WhiteKernel(noise_level=noise_init) + ConstantKernel(1.0) * mat


def _matern_length_scales(kernel, out=None):
    """Collect every learned Matern length scale in a kernel tree."""
    if out is None:
        out = []
    for attr in ("k1", "k2"):
        child = getattr(kernel, attr, None)
        if child is not None:
            _matern_length_scales(child, out)
    if isinstance(kernel, Matern):
        out.append(np.atleast_1d(kernel.length_scale))
    return out


def warn_on_bound_length_scale(gpr, len_bounds, epsilon_frac=0.01):
    """The paper's warning: the learned length scale sitting on its bounds is
    indicative of potential over- or under-fitting. Warn once per fit."""
    import warnings
    lo, hi = (float(len_bounds[0]), float(len_bounds[1]))
    for ls in _matern_length_scales(gpr.kernel_):
        ls = np.atleast_1d(ls)
        eps = epsilon_frac * (hi - lo)
        if np.any(ls <= lo + eps) or np.any(ls >= hi - eps):
            warnings.warn(
                "The learned GP length scale reached its configured bounds "
                f"[{lo}, {hi}], indicative of potential over-fitting or "
                "under-fitting; consider widening the bounds.", UserWarning)
            return


def kappa_schedule(n_obs, schedule="log", kappa0=50.0, linear_step=1.25):
    if schedule == "log":
        return kappa0 / np.log(n_obs + 1)
    if schedule == "static":
        return kappa0
    if schedule == "linear":
        return max(kappa0 - linear_step * n_obs, 0.1)
    raise ValueError(schedule)


class SklearnGPBackend:
    """GP surrogate on the as-configured kernel; alpha array enables heteroscedastic noise (heteroscedastic noise)."""

    def __init__(self, nu=2.0, len_bounds=(0.1, 1.0), noise_init=0.1, fix_amplitude=True,
                 alpha=None, random_state=0):
        self.nu = nu
        self.len_bounds = len_bounds
        self.noise_init = noise_init
        self.fix_amplitude = fix_amplitude
        self.alpha = alpha
        self.random_state = random_state
        self.gpr = None

    def _kernel(self):
        return intended_kernel(nu=self.nu, len_bounds=self.len_bounds, noise_init=self.noise_init,
                               fix_amplitude=self.fix_amplitude)

    def fit(self, X, y, y_var=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        std = np.std(y)
        y_norm = y - np.mean(y) if std == 0 else (y - np.mean(y)) / std
        alpha = self.alpha if self.alpha is not None else (np.asarray(y_var, float) if y_var is not None else 1e-10)
        self.gpr = GaussianProcessRegressor(kernel=self._kernel(), random_state=self.random_state,
                                            normalize_y=False, alpha=alpha)
        self.gpr.fit(X, y_norm)
        warn_on_bound_length_scale(self.gpr, self.len_bounds)
        self._y_mean = float(np.mean(y))
        self._y_std = float(std) if std > 0 else 1.0

    def posterior(self, X_cand):
        mu, sd = self.gpr.predict(np.asarray(X_cand, float), return_std=True)
        return Posterior(mean=mu * self._y_std + self._y_mean, variance=(sd * self._y_std) ** 2)

    def posterior_cov(self, X_cand):
        """Full latent posterior covariance over the candidates (for lookahead policies)."""
        cov = self.gpr.predict(np.asarray(X_cand, float), return_cov=True)[1]
        return cov * (self._y_std ** 2)

    def observation_variance(self, X_cand):
        """Predictive variance of a *new observation* (latent variance + learned White-kernel
        noise), in data units."""
        sd = self.gpr.predict(np.asarray(X_cand, float), return_std=True)[1]
        latent = (sd * self._y_std) ** 2
        try:
            noise = float(self.gpr.kernel_.k1.noise_level) * (self._y_std ** 2)
        except Exception:
            noise = 0.0
        return latent + noise

    def state(self):
        return {"backend": "sklearn_gp", "kernel": str(self.gpr.kernel_) if self.gpr else None,
                "fix_amplitude": self.fix_amplitude, "nu": self.nu}


class UCBPolicy:
    def __init__(self, schedule="log", kappa0=50.0):
        self.schedule = schedule
        self.kappa0 = kappa0

    def score(self, posterior, step=0, y_best=None, y=None, **kwargs):
        kappa = kappa_schedule(step, self.schedule, self.kappa0)
        return posterior.mean + kappa * np.sqrt(posterior.variance)


class GPUCBStrategy(SearchStrategy):
    """Back-compatible constructor: accepts the Phase-4 kwargs and builds SklearnGPBackend + UCBPolicy."""

    def __init__(self, kappa_schedule="log", kappa0=50.0, nu=2.0, fix_amplitude=True,
                 len_bounds=(0.1, 1.0), noise_init=0.1, random_state=0, selection_policy="ucb", alpha=None):
        backend = SklearnGPBackend(nu=nu, len_bounds=len_bounds, noise_init=noise_init,
                                   fix_amplitude=fix_amplitude, alpha=alpha, random_state=random_state)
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
        elif selection_policy == "mes":
            from .policies import MESPolicy
            pol = MESPolicy()
        else:
            raise ValueError(selection_policy)
        super().__init__(backend, pol, name="gp_ucb")
        self.kappa_schedule = kappa_schedule
        self.kappa0 = kappa0
        self.fix_amplitude = fix_amplitude
        self.random_state = random_state
        self.selection_policy_name = selection_policy


class GPFixedNoiseStrategy(SearchStrategy):
    """GP-UCB with per-observation noise (heteroscedastic, roadmap A2.1): pass the
    per-block metric variances (e.g., GLM standard errors squared) via `y_var` when
    calling `select_next`; the FixedNoiseGP backend turns them into the GP noise
    (alpha array), so low-precision blocks are down-weighted automatically."""

    name = "gp_fixednoise"

    def __init__(self, kappa_schedule="log", kappa0=50.0, nu=2.0, fix_amplitude=True,
                 random_state=0, selection_policy="ucb"):
        backend = FixedNoiseGPBackend(nu=nu, fix_amplitude=fix_amplitude, random_state=random_state)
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
        elif selection_policy == "mes":
            from .policies import MESPolicy
            pol = MESPolicy()
        else:
            raise ValueError(selection_policy)
        super().__init__(backend, pol, name="gp_fixednoise")
        self.selection_policy_name = selection_policy
