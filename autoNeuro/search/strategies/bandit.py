"""Empirical bandit strategies for fixed-budget best-task identification (roadmap A1.1).

Surrogate-free baselines: they maintain per-task statistics (counts, mean, standard
deviation) over the observed block metrics and select the next task to pull directly.
They are the bandit-litterature baselines (LUCB: Kalyanakrishnan et al. 2012;
successive elimination: Even-Dar et al. 2006) for the neuroadaptive setting, where a
session is a fixed-budget best-arm identification problem (~50 noisy pulls, identify
the best task).

Both strategies are deterministic given an explicit RNG and accept the `y_var` argument
for interface compatibility (they ignore it: no surrogate, no noise model).
"""
import numpy as np

from .base import SearchStrategy


def _task_indices(X, points):
    """Nearest-task index for each visited coordinate."""
    X = np.asarray(X, float)
    if X.size == 0:
        return np.zeros(0, dtype=int)
    X = X.reshape(len(X), -1)
    pts = np.asarray(points, float).reshape(len(points), -1)
    d2 = ((X[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    return np.argmin(d2, axis=1)


class EmpiricalBanditStrategy(SearchStrategy):
    """Base class: per-task statistics over the observed metrics."""

    name = "empirical_bandit"

    def __init__(self, seed=0):
        super().__init__(backend=None, selection_policy=None, name=self.name)
        self.seed = seed

    def _stats(self, X, y, task_space):
        idx = _task_indices(X, task_space.points)
        y = np.asarray(y, float)
        n = len(task_space.points)
        counts = np.bincount(idx, minlength=n).astype(float)
        sums = np.bincount(idx, weights=y, minlength=n)
        sumsq = np.bincount(idx, weights=y ** 2, minlength=n)
        mean = np.where(counts > 0, sums / np.maximum(counts, 1.0), 0.0)
        var = np.where(counts > 1, (sumsq - counts * mean ** 2) / np.maximum(counts - 1, 1.0), 1.0)
        return counts, mean, np.sqrt(np.maximum(var, 1e-12))


class LUCBStrategy(EmpiricalBanditStrategy):
    """Lower-Upper Confidence Bound (LUCB): pull the more uncertain of the two tasks
    with the highest empirical mean. Unvisited tasks are pulled first (one pass over
    the grid). Gaussian confidence bounds: width = beta * sd / sqrt(count)."""

    name = "lucb"

    def __init__(self, beta=2.0, seed=0):
        super().__init__(seed=seed)
        self.beta = beta
        self.name = "lucb"

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        counts, mean, sd = self._stats(X, y, task_space)
        width = self.beta * sd / np.sqrt(np.maximum(counts, 1.0))
        ucb = mean + width
        acq = ucb  # selection scores = UCB values (for the decision record)
        unvisited = np.where(counts == 0)[0]
        if len(unvisited):
            cand = int(rng.choice(unvisited))
        else:
            order = np.argsort(-mean)
            top1, top2 = int(order[0]), int(order[1])
            cand = top1 if width[top1] >= width[top2] else top2
        return np.asarray(task_space.points)[cand], acq


class SuccessiveEliminationStrategy(EmpiricalBanditStrategy):
    """Successive elimination: pull uniformly among the non-eliminated tasks; a task is
    eliminated once its UCB falls below the maximum LCB of the remaining tasks. Scores
    of eliminated tasks are -inf in the returned selection vector."""

    name = "successive_elimination"

    def __init__(self, beta=2.0, seed=0):
        super().__init__(seed=seed)
        self.beta = beta
        self.name = "successive_elimination"

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        counts, mean, sd = self._stats(X, y, task_space)
        width = self.beta * sd / np.sqrt(np.maximum(counts, 1.0))
        ucb = mean + width
        lcb = mean - width
        active = np.ones(len(task_space.points), bool)
        if counts.sum() >= 2:
            active = ucb >= lcb.max()  # eliminate tasks whose UCB < global max LCB
            if not active.any():
                active[:] = True  # never eliminate the last task
        acq = np.where(active, ucb, -np.inf)
        pool = np.where(active)[0]
        cand = int(rng.choice(pool))
        return np.asarray(task_space.points)[cand], acq

class UCB1BanditStrategy(EmpiricalBanditStrategy):
    """UCB1 (Auer et al. 2002) over the per-task empirical means, exploration
    constant c = 1 (the paper's battery setting)."""

    name = "bandit_ucb1"

    def __init__(self, c=1.0, seed=0):
        super().__init__()
        self.name = "bandit_ucb1"
        self.c = float(c)
        self.seed = int(seed)

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        counts, mean, sd = self._stats(X, y, task_space)
        n_total = counts.sum()
        score = mean + self.c * np.sqrt(2.0 * np.log(max(n_total, 1)) / np.maximum(counts, 1e-12))
        score[counts == 0] = np.inf             # pull unpulled tasks first
        best = np.where(np.isclose(score, score.max()))[0]
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        return task_space.points[rng.choice(best)], score


class ThompsonBanditStrategy(EmpiricalBanditStrategy):
    """Thompson sampling over per-task Gaussian posteriors, prior standard
    deviation 10 (the paper's battery setting)."""

    name = "bandit_thompson"

    def __init__(self, prior_sd=10.0, seed=0):
        super().__init__()
        self.name = "bandit_thompson"
        self.prior_sd = float(prior_sd)
        self.seed = int(seed)

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        counts, mean, sd = self._stats(X, y, task_space)
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        # normal-normal conjugate with observation variance 1 (data units)
        post_var = 1.0 / (1.0 / self.prior_sd ** 2 + counts)
        post_mean = post_var * (mean * counts)
        draws = rng.normal(post_mean, np.sqrt(post_var))
        draws[counts == 0] = np.inf
        best = np.where(np.isclose(draws, draws.max()))[0]
        return task_space.points[rng.choice(best)], draws

