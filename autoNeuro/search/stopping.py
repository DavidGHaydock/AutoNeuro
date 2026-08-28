"""Stopping rules (early convergence)."""
import numpy as np


class StableArgmaxRule:
    """Stop when the posterior-mean argmax has been identical for k consecutive search-module decisions."""

    def __init__(self, k=3, tol=1e-9):
        self.k = k
        self.tol = tol

    def should_stop(self, argmax_history):
        if len(argmax_history) < self.k:
            return False
        return all(np.allclose(argmax_history[-1], h, atol=self.tol) for h in argmax_history[-self.k:])


class PosteriorVarianceRule:
    """Stop when the posterior variance at the argmax drops below a threshold (or the top-1 share
    of variance is small). Threshold relative to the initial variance."""

    def __init__(self, frac=0.05, min_decisions=5):
        self.frac = frac
        self.min_decisions = min_decisions
        self._init_var = None

    def should_stop(self, posterior_vars):
        if self._init_var is None and len(posterior_vars):
            self._init_var = float(np.max(posterior_vars[-1]))
        if len(posterior_vars) < self.min_decisions:
            return False
        v = float(np.max(posterior_vars[-1]))
        return self._init_var is not None and v <= self.frac * self._init_var


class PosteriorArgmaxRule:
    """Fixed-confidence best-task identification (roadmap A4.1): stop once the
    Monte-Carlo posterior probability that some task is the argmax of the response
    surface reaches 1 - delta (after a minimum number of search decisions). Samples
    are drawn independently per task marginal, so the argmax probability is a
    marginal-approximation of the joint posterior (documented approximation)."""

    def __init__(self, delta=0.05, min_decisions=5, n_samples=2000, seed=0):
        self.delta = delta
        self.min_decisions = min_decisions
        self.n_samples = n_samples
        self.seed = seed

    def should_stop(self, posterior, n_decisions):
        if n_decisions < self.min_decisions:
            return False
        rng = np.random.default_rng(self.seed + int(n_decisions))
        samples = posterior.sample(self.n_samples, rng=rng)
        counts = np.bincount(np.argmax(samples, axis=1), minlength=len(posterior.mean))
        p_max = float(counts.max()) / self.n_samples
        return p_max >= 1.0 - self.delta


def get_stopping_rule(name="none", **kwargs):
    if name == "none":
        return None
    if name == "stable_argmax":
        return StableArgmaxRule(**kwargs)
    if name == "posterior_variance":
        return PosteriorVarianceRule(**kwargs)
    if name == "posterior_argmax":
        return PosteriorArgmaxRule(**kwargs)
    raise ValueError(name)
