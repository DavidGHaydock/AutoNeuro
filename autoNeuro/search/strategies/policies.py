"""Selection policies: UCB, EI, Thompson and BALD."""
import numpy as np
from .base import Posterior


class EIPolicy:
    """Expected Improvement over the incumbent best (xi = exploration slack)."""

    def __init__(self, xi=0.05):
        self.xi = xi

    def score(self, posterior, step=0, y_best=None, y=None):
        from scipy.stats import norm
        mu, var = posterior.mean, np.clip(posterior.variance, 0, None)
        sd = np.sqrt(var)
        if y_best is None or np.all(sd == 0):
            return mu
        imp = mu - y_best - self.xi
        z = imp / sd
        return imp * norm.cdf(z) + sd * norm.pdf(z)


class ThompsonPolicy:
    """Thompson sampling from the posterior (one draw per candidate set)."""

    def __init__(self, seed=0):
        self.seed = seed

    def score(self, posterior, step=0, y_best=None, y=None):
        rng = np.random.default_rng(self.seed + step)
        return posterior.sample(1, rng=rng)[0]


class BALDPolicy:
    """Information-gain / uncertainty sampling: for a GP with constant noise, BALD ~ predictive
    variance (Houlsby et al. 2011; Gal et al. 2017). Scores unexplored regions highest."""

    def score(self, posterior, step=0, y_best=None, y=None):
        return posterior.variance
