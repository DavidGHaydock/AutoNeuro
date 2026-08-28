"""Safe search: constrain task selection to tasks whose predicted safety meets a
threshold — roadmap A1.5 (SafeOpt-style constraint; Sui et al. 2015; precedent:
SAFE-OPT for deep-brain-stimulation parameter search).

The wrapper composes with any surrogate-based base strategy: after the base computes
the surrogate posterior, a required user-supplied `safety_fn(posterior, task_space)`
returns P(safe | task) for every candidate task; only tasks with P(safe) >= threshold
are eligible for selection. If no task is safe, the wrapper falls back to the task(s)
with the highest safety score (ties broken by RNG), so the loop never stalls.
Constructing the wrapper without a `safety_fn` raises ValueError (a permissive default
would silently disable the constraint).
"""
import numpy as np

from .base import SearchStrategy


class SafeSearchStrategy(SearchStrategy):
    """Wrapper around a surrogate-based base strategy with a safety constraint."""

    name = "safe"

    def __init__(self, base_name="gp_ucb", base_kwargs=None, safety_fn=None,
                 threshold=0.9, seed=0):
        # lazy import to avoid a circular import at registry-load time
        from . import get_strategy
        self.base = get_strategy(base_name, **(base_kwargs or {}))
        if getattr(self.base, "backend", None) is None:
            raise ValueError("safe requires a surrogate-based base strategy (e.g., gp_ucb)")
        if safety_fn is None:
            raise ValueError("safe requires a safety_fn(posterior, task_space) -> P(safe|task); "
                             "a permissive default would silently disable the constraint")
        self.safety_fn = safety_fn
        self.threshold = float(threshold)
        self.seed = seed
        super().__init__(backend=self.base.backend, selection_policy=self.base.selection_policy,
                         name="safe")

    def _safety(self, posterior, task_space):
        p = np.asarray(self.safety_fn(posterior, task_space), float)
        if p.shape != (len(task_space.points),):
            raise ValueError("safety_fn must return one value per candidate task")
        return np.clip(p, 0.0, 1.0)

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        points = np.asarray(task_space.points, float)
        self.base.backend.fit(np.asarray(X, float), np.asarray(y, float), y_var)
        post = self.base.backend.posterior(points)
        p_safe = self._safety(post, task_space)
        eligible = p_safe >= self.threshold
        if not eligible.any():
            eligible = np.isclose(p_safe, p_safe.max())
        score = np.asarray(self.base.selection_policy.score(
            post, step=len(y), y_best=float(np.max(y)) if len(y) else None,
            y=np.asarray(y, float), **self.base._policy_kwargs(points)), float)
        acq = np.full(len(points), -np.inf)
        acq[eligible] = score[eligible]
        best = np.where(np.isclose(acq, acq.max()))[0]
        return task_space.points[rng.choice(best)], acq
