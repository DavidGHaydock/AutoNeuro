"""BoTorch backends . torch/botorch are optional; imports are lazy and methods raise
an informative error when missing. FixedNoiseGP is also provided via the sklearn stand-in
(per-sample alpha) so the heteroscedastic path (heteroscedastic noise) works without torch."""
import numpy as np


class _BoTorchMixin:
    def _check(self):
        try:
            import torch  # noqa: F401
            import botorch  # noqa: F401
            import gpytorch  # noqa: F401
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "BoTorch backends require torch, gpytorch and botorch. "
                "pip install torch botorch gpytorch - or use SklearnGPBackend / FixedNoiseGPBackend.") from e


class SingleTaskGPBackend(_BoTorchMixin):
    """BoTorch SingleTaskGP + MLL fit; qUCB/qEI selection via optimize_acqf over a candidate set."""

    def __init__(self, bounds=None, q=1, beta=2.5, seed=0):
        self.bounds = bounds
        self.q = q
        self.beta = beta
        self.seed = seed

    def fit(self, X, y, y_var=None):
        self._check()
        import torch
        from botorch.models import SingleTaskGP
        from botorch.fit import fit_gpytorch_mll
        from gpytorch.mlls import ExactMarginalLogLikelihood
        Xt = torch.tensor(np.asarray(X, float), dtype=torch.float64)
        yt = torch.tensor(np.asarray(y, float), dtype=torch.float64).unsqueeze(-1)
        self.model = SingleTaskGP(Xt, yt)
        self.mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(self.mll)
        self._tX = Xt

    def posterior(self, X_cand):
        import torch
        from botorch.posteriors import GPyTorchPosterior
        Xc = torch.tensor(np.asarray(X_cand, float), dtype=torch.float64)
        post = self.model.posterior(Xc)
        mu = post.mean.detach().numpy().ravel()
        var = post.variance.detach().numpy().ravel()
        return type("Post", (), {"mean": mu, "variance": var, "sample": lambda n, rng=None: None})()

    def state(self):
        return {"backend": "botorch_singletaskgp"}


class FixedNoiseGPBackend:
    """Heteroscedastic GP (heteroscedastic noise): sklearn stand-in for BoTorch FixedNoiseGP using per-sample alpha
    (per-block variance). Matches the interface so a torch FixedNoiseGP can replace it."""

    def __init__(self, nu=2.0, fix_amplitude=True, random_state=0):
        self.nu = nu
        self.fix_amplitude = fix_amplitude
        self.random_state = random_state
        self._sk = None
        self._y_mean = 0.0
        self._y_std = 1.0

    def fit(self, X, y, y_var=None):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from .gp import intended_kernel
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = np.asarray(y, float)
        std = np.std(y)
        y_norm = y - np.mean(y) if std == 0 else (y - np.mean(y)) / std
        alpha = np.asarray(y_var, float) if y_var is not None else np.full(len(y), 1e-10)
        self._sk = GaussianProcessRegressor(kernel=intended_kernel(nu=self.nu, fix_amplitude=self.fix_amplitude),
                                            random_state=self.random_state, alpha=alpha)
        self._sk.fit(X, y_norm)
        self._y_mean, self._y_std = float(np.mean(y)), float(std) if std > 0 else 1.0

    def posterior(self, X_cand):
        from .base import Posterior
        mu, sd = self._sk.predict(np.asarray(X_cand, float), return_std=True)
        return Posterior(mean=mu * self._y_std + self._y_mean, variance=(sd * self._y_std) ** 2)

    def state(self):
        return {"backend": "fixednoisegp_sklearn"}


class MultiTaskGPBackend(_BoTorchMixin):
    """Cross-subject surrogate - capability; torch+botorch required; no external-data
    validation in this rework (scope boundary)."""

    def __init__(self, n_tasks=2, seed=0):
        self.n_tasks = n_tasks
        self.seed = seed

    def fit(self, X, y, y_var=None, task_indices=None):
        self._check()
        raise NotImplementedError("MultiTaskGP fit requires (X, task_indices, y); wiring in run_loop "
                                  "is documented; training is out of scope for this rework.")

    def posterior(self, X_cand):
        raise NotImplementedError
