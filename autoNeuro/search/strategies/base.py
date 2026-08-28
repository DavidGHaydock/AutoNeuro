"""SurrogateBackend / SelectionPolicy split + SearchStrategy compatibility layer."""
from dataclasses import dataclass
from typing import Optional, Protocol
import numpy as np


@dataclass
class Posterior:
    mean: np.ndarray
    variance: np.ndarray

    def sample(self, n: int = 1, rng: Optional[np.random.Generator] = None):
        rng = rng if rng is not None else np.random.default_rng(0)
        return rng.normal(self.mean, np.sqrt(np.clip(self.variance, 0, None)), size=(n, len(self.mean)))


class SurrogateBackend(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray, y_var: Optional[np.ndarray] = None) -> None: ...
    def posterior(self, X_cand: np.ndarray) -> Posterior: ...
    def state(self) -> dict: ...


class SelectionPolicy(Protocol):
    def score(self, posterior: Posterior, step: int = 0, y_best: Optional[float] = None,
              y: Optional[np.ndarray] = None, **kwargs) -> np.ndarray: ...


class SearchStrategy:
    """Compatibility layer over (backend, selection_policy) - keeps the Phase-4 select_next/selection API."""

    name = "base"

    def __init__(self, backend: SurrogateBackend, selection_policy: SelectionPolicy, name: str = "base"):
        self.backend = backend
        self.selection_policy = selection_policy
        self.name = name

    def _policy_kwargs(self, points):
        """Extra kwargs for lookahead policies (knowledge gradient): predictive observation
        variance and full posterior covariance, when the surrogate backend provides them."""
        kwargs = {}
        if hasattr(self.backend, "observation_variance"):
            try:
                kwargs["obs_variance"] = self.backend.observation_variance(points)
            except Exception:
                pass
        if hasattr(self.backend, "posterior_cov"):
            try:
                kwargs["cov"] = self.backend.posterior_cov(points)
            except Exception:
                pass
        return kwargs

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        points = np.asarray(task_space.points, float)
        self.backend.fit(X, y, y_var)
        post = self.backend.posterior(points)
        acq = self.selection_policy.score(post, step=len(y),
                                          y_best=float(np.max(y)) if len(y) else None,
                                          y=y, **self._policy_kwargs(points))
        acq = np.asarray(acq, float)
        rng = rng if rng is not None else np.random.default_rng(0)
        best = np.where(np.isclose(acq, acq.max()))[0]
        return task_space.points[rng.choice(best)], acq

    def selection(self, X, y, task_space, y_var=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        points = np.asarray(task_space.points, float)
        self.backend.fit(X, y, y_var)
        post = self.backend.posterior(points)
        return self.selection_policy.score(post, step=len(y),
                                           y_best=float(np.max(y)) if len(y) else None,
                                           y=y, **self._policy_kwargs(points))

    def predict(self, X, y, task_space):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.backend.fit(X, y)
        post = self.backend.posterior(np.asarray(task_space.points, float))
        return post.mean, np.sqrt(post.variance)
