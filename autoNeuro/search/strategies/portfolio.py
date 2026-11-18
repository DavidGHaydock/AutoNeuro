# truth abuv owt
"""Portfolio / hedged selection (roadmap A3.3): GP-Hedge (Hoffman et al. 2011)
across the acquisition-policy family.

The portfolio maintains a weight per policy and, at each block, selects the
candidate that maximises the weighted (softmax-normalised) combination of the
policies' scores. Weights are updated GP-Hedge style with the full-information
reward proxy: each policy proposes its own best candidate; the policy whose
candidate was selected receives the observed metric, and every other policy
receives the posterior mean at its own candidate — the GP stand-in for the
counterfactual observation. Robust to policy mis-specification: policies that
keep proposing high-reward candidates gain weight, whichever policy is picked.
"""
import numpy as np

from .base import SearchStrategy
from .gp import SklearnGPBackend, UCBPolicy
from .policies import EIPolicy, ThompsonPolicy, BALDPolicy, KnowledgeGradientPolicy, MESPolicy


DEFAULT_POLICIES = {
    "ucb": UCBPolicy(schedule="log", kappa0=50.0),
    "ei": EIPolicy(),
    "thompson": ThompsonPolicy(),
    "bald": BALDPolicy(),
    "kg": KnowledgeGradientPolicy(),
    "mes": MESPolicy(),
}


class PortfolioStrategy(SearchStrategy):
    """GP-Hedge over the acquisition-policy family."""

    name = "portfolio"

    def __init__(self, policies=None, eta=1.0, nu=2.0, len_bounds=(0.1, 1.0),
                 noise_init=0.1, fix_amplitude=True, random_state=0):
        self.policies = dict(DEFAULT_POLICIES if policies is None else policies)
        if not self.policies:
            raise ValueError("portfolio needs at least one policy")
        self.eta = float(eta)
        self.random_state = random_state
        backend = SklearnGPBackend(nu=nu, len_bounds=len_bounds, noise_init=noise_init,
                                   fix_amplitude=fix_amplitude, random_state=random_state)
        super().__init__(backend, None, name="portfolio")
        self._names = list(self.policies)
        self._w_log = np.zeros(len(self._names))          # log-weights
        self._pending = None                              # (chosen, per-policy props, means)

    def _weights(self):
        w = np.exp(self._w_log - np.max(self._w_log))
        return w / w.sum()

    def _scores(self, post, points):
        step_kwargs = self._policy_kwargs(points)
        out = []
        for name in self._names:
            s = np.asarray(self.policies[name].score(
                post, step=getattr(self, "_step", 0),
                y_best=getattr(self, "_y_best", None),
                y=getattr(self, "_y", None), **step_kwargs), float)
            sd = s.std()
            s = (s - s.mean()) / sd if sd > 1e-12 else s - s.mean()   # comparable scales
            out.append(s)
        return np.stack(out)

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        points = np.asarray(task_space.points, float)
        rng = rng if rng is not None else np.random.default_rng(self.random_state)

        # hedge update with the reward observed since the previous call
        if self._pending is not None and len(y) > 0:
            chosen, props, means = self._pending
            r = np.asarray(means, float).copy()
            r[np.where(np.isclose(props, chosen))[0]] = y[-1]
            sd = r.std()
            r = (r - r.mean()) / sd if sd > 1e-12 else r - r.mean()
            self._w_log = self._w_log + self.eta * r
            self._pending = None

        self.backend.fit(X, y, y_var)
        post = self.backend.posterior(points)
        self._step = len(y)
        self._y_best = float(np.max(y)) if len(y) else None
        self._y = y
        scores = self._scores(post, points)
        combined = self._weights() @ scores
        best = np.where(np.isclose(combined, combined.max()))[0]
        chosen = float(np.asarray(points).ravel()[rng.choice(best)])
        props = np.array([points[int(np.argmax(scores[i]))] for i in range(len(self._names))])
        means = np.array([post.mean[int(np.argmin(np.abs(points - props[i])))] for i in range(len(self._names))])
        self._pending = (chosen, props, means)
        return np.array([chosen]), combined
