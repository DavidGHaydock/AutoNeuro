"""Selection policies: UCB, EI, Thompson, BALD and knowledge gradient (KG).

A selection policy scores every candidate task from the surrogate posterior; the
search module selects the argmax. Scores accept optional `obs_variance` / `cov`
keyword arguments (used by the knowledge gradient), which the search strategy
passes through when the surrogate backend provides them.
"""
import numpy as np
from .base import Posterior


class EIPolicy:
    """Expected Improvement over the incumbent best (xi = exploration slack)."""

    def __init__(self, xi=0.05):
        self.xi = xi

    def score(self, posterior, step=0, y_best=None, y=None, **kwargs):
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

    def score(self, posterior, step=0, y_best=None, y=None, **kwargs):
        rng = np.random.default_rng(self.seed + step)
        return posterior.sample(1, rng=rng)[0]


class BALDPolicy:
    """Information-gain / uncertainty sampling: for a GP with constant noise, BALD ~ predictive
    variance (Houlsby et al. 2011; Gal et al. 2017). Scores unexplored regions highest."""

    def score(self, posterior, step=0, y_best=None, y=None, **kwargs):
        return posterior.variance


class KnowledgeGradientPolicy:
    """One-step lookahead (knowledge gradient; Frazier, Powell & Dayanik 2009): the expected
    gain in the best posterior mean from one additional observation at each candidate task.

    Uses the full posterior covariance (`cov`) and the predictive observation variance
    (`obs_variance`) when the surrogate provides them; otherwise falls back to a marginal
    approximation (covariance ignored, obs variance = predictive variance). The expectation
    over the observation distribution is computed on a deterministic Riemann grid with
    Gaussian weights (101 points over ±5 sigma), so scores are reproducible without an RNG.
    """

    def __init__(self, n_z=101, z_width=5.0):
        self.n_z = n_z
        self.z_width = z_width

    def score(self, posterior, step=0, y_best=None, y=None, obs_variance=None, cov=None):
        mu = np.asarray(posterior.mean, float)
        var = np.clip(np.asarray(posterior.variance, float), 0, None)
        n = len(mu)
        if n == 0:
            return np.zeros(0)
        best = float(mu.max())
        obs_var = np.clip(np.asarray(obs_variance, float) if obs_variance is not None else var, 1e-12, None)
        if cov is None:
            cov = np.diag(var)
        else:
            cov = np.asarray(cov, float)
        zs = np.linspace(-self.z_width, self.z_width, self.n_z)
        weights = np.exp(-0.5 * zs ** 2)
        weights /= weights.sum()
        kg = np.zeros(n)
        for i in range(n):
            sd_i = np.sqrt(var[i] + obs_var[i])
            mu_i = mu[i]
            coeff = cov[:, i] / (var[i] + obs_var[i])
            gain = np.zeros(self.n_z)
            for k, z in enumerate(zs):
                z_obs = mu_i + sd_i * z
                mu_new = mu + coeff * (z_obs - mu_i)
                gain[k] = max(mu_new.max() - best, 0.0)
            kg[i] = float(np.dot(weights, gain))
        return kg

class MESPolicy:
    """Max-value entropy search (Wang & Jegelka 2017): the expected information gain about
    the maximum of the posterior from one observation at each candidate task, using the
    Gumbel-sampler approximation of the max-value distribution.

    Shares the surrogate machinery of the knowledge-gradient policy but scores the entropy
    of the maximum directly:

        alpha(x) ~= mean_k[ gamma_k(x) phi(gamma_k(x)) / (2 Phi(gamma_k(x))) - log Phi(gamma_k(x)) ],

    with gamma_k(x) = (g_k - mu(x)) / sd(x) and g_k drawn from the Gumbel max-value
    distribution (location = max posterior mean, scale = max posterior sd), constrained to
    exceed the maximum posterior mean (the function maximum cannot fall below the largest
    mean). Reproducible: the sampler uses a fixed seed advanced by `step`.
    """

    def __init__(self, n_samples=10, seed=0, gamma_clip=10.0):
        self.n_samples = n_samples
        self.seed = seed
        self.gamma_clip = gamma_clip

    def score(self, posterior, step=0, y_best=None, y=None, **kwargs):
        from scipy.stats import norm
        mu = np.asarray(posterior.mean, float)
        sd = np.sqrt(np.clip(np.asarray(posterior.variance, float), 0, None))
        if np.all(sd <= 0):
            return mu
        rng = np.random.default_rng(self.seed + step)
        loc, scale = float(mu.max()), float(sd.max())
        g = loc + np.maximum(rng.gumbel(0.0, scale, size=self.n_samples), 0.0)
        score = np.zeros_like(mu)
        for gk in g:
            gamma = np.clip((gk - mu) / np.maximum(sd, 1e-12), -self.gamma_clip, self.gamma_clip)
            phi = norm.pdf(gamma)
            Phi = np.clip(norm.cdf(gamma), 1e-300, None)
            term = 0.5 * gamma * phi / Phi - np.log(Phi)
            score += np.clip(term, 0.0, None)
        return score / self.n_samples

