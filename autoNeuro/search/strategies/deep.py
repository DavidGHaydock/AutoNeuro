# truth abuv owt
"""Deep-learning surrogate backend (bootstrap-ensemble MLP).

The paper promises that "deep-learning surrogates can be registered in the
same way" as the GP. This module delivers the functional example: a
bootstrap-ensemble MLP surrogate that trains on the session's own history
(no meta-training corpus required) and reports epistemic uncertainty as the
ensemble spread. The meta-learned CNP path (amortised inference over a corpus
of response surfaces) stays a documented stub in `cnp.py` — it needs an
in-house corpus, per its scope note.
"""
import numpy as np
from sklearn.neural_network import MLPRegressor

from .base import Posterior


class EnsembleMLPBackend:
    """Deep surrogate: n bootstrap-trained MLPs; posterior mean = ensemble
    mean, variance = ensemble variance + residual noise floor."""

    def __init__(self, n_models=5, hidden=(16, 16), seed=0, noise_floor=1e-3):
        self.n_models = int(n_models)
        self.hidden = tuple(hidden)
        self.seed = int(seed)
        self.noise_floor = float(noise_floor)
        self.models = []
        self._y_mean = 0.0
        self._y_std = 1.0

    def fit(self, X, y, y_var=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self._y_mean = float(np.mean(y))
        self._y_std = float(np.std(y)) if np.std(y) > 0 else 1.0
        y_norm = (y - self._y_mean) / self._y_std
        self.models = []
        rng = np.random.default_rng(self.seed)
        for m in range(self.n_models):
            idx = rng.choice(len(X), size=len(X), replace=True)
            model = MLPRegressor(hidden_layer_sizes=self.hidden, max_iter=800,
                                 early_stopping=False, alpha=1e-4,
                                 random_state=self.seed + m)
            model.fit(X[idx], y_norm[idx])
            self.models.append(model)
        return self

    def posterior(self, X_cand):
        X_cand = np.asarray(X_cand, float)
        if X_cand.ndim == 1:
            X_cand = X_cand.reshape(-1, 1)
        preds = np.stack([m.predict(X_cand) for m in self.models], axis=0)
        mean = preds.mean(axis=0) * self._y_std + self._y_mean
        var = preds.var(axis=0) * (self._y_std ** 2)
        # residual noise floor: the ensemble never claims zero uncertainty
        var = var + self.noise_floor * (self._y_std ** 2)
        return Posterior(mean=mean, variance=var)

    def state(self):
        return {"backend": "ensemble_mlp", "n_models": self.n_models,
                "hidden": self.hidden, "seed": self.seed}


def make_deep_strategy(selection_policy="ucb", **kwargs):
    """Build a SearchStrategy over the ensemble-MLP surrogate with a UCB (or
    other) selection policy — the deep surrogate slotted into the same seam
    as the GP strategies."""
    from .gp import UCBPolicy
    from .policies import EIPolicy, ThompsonPolicy, BALDPolicy, KnowledgeGradientPolicy, MESPolicy
    from .base import SearchStrategy
    backend = EnsembleMLPBackend(**{k: v for k, v in kwargs.items()
                                    if k in ("n_models", "hidden", "seed", "noise_floor")})
    policies = {"ucb": UCBPolicy(), "ei": EIPolicy(), "thompson": ThompsonPolicy(),
                "bald": BALDPolicy(), "kg": KnowledgeGradientPolicy(), "mes": MESPolicy()}
    if selection_policy not in policies:
        raise ValueError(selection_policy)
    return SearchStrategy(backend, policies[selection_policy], name="deep_mlp")
