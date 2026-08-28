"""Refactored search module: strategies + selection policies + stopping rule .
Backward compatible: select_next_task(X, y, task_space, burn_in, save_path)"""
import time
import numpy as np

from .strategies import get_strategy
from .stopping import get_stopping_rule, StableArgmaxRule, PosteriorVarianceRule, PosteriorArgmaxRule
from ..core.config import config
from ..utils.saving import save_decision_record


class SearchModule:
    def __init__(self, cfg=None):
        self.config = cfg if cfg is not None else config
        self.strategy = get_strategy(self.config.search_strategy, **self.config.strategy_kwargs)
        self.stopping_rule = get_stopping_rule(self.config.stopping_rule, **self.config.stopping_kwargs)
        self._argmax_history = []
        self._posterior_var_history = []

    def select_next_task(self, X, y, task_space, burn_in=False, save_path=None, rng=None, y_var=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        if burn_in:
            # burn-in: uniform over unvisited points (simple, deterministic-ish)
            Xa = np.asarray(X, float)
            if Xa.ndim == 1:
                Xa = Xa.reshape(-1, 1)
            visited = {tuple(np.round(p, 9)) for p in Xa}
            cands = [i for i, p in enumerate(task_space.points) if tuple(np.round(p, 9)) not in visited]
            i = int(rng.choice(cands)) if cands else int(rng.integers(len(task_space.points)))
            point = task_space.points[i]
            acq = np.zeros(len(task_space.points)); acq[i] = 1.0
        else:
            point, acq = self.strategy.select_next(X, y, task_space, rng=rng, y_var=y_var)
        task_id = task_space.coord_of(point)
        if save_path:
            record = self._make_record(X, y, task_space, point, task_id, acq, rng, y_var)
            save_decision_record(record, save_path, block_id=len(X))
        return task_id

    def should_stop(self, X, y, task_space):
        """Update convergence bookkeeping and consult the configured stopping rule."""
        if self.stopping_rule is None or len(y) == 0:
            return False
        try:
            post = self.strategy.predict(X, y, task_space) if hasattr(self.strategy, "predict") else (None, None)
        except Exception:
            post = (None, None)
        if post[0] is not None:
            self._argmax_history.append(task_space.points[int(np.argmax(post[0]))])
            self._posterior_var_history.append(post[1])
            if isinstance(self.stopping_rule, StableArgmaxRule):
                return self.stopping_rule.should_stop(self._argmax_history)
            if isinstance(self.stopping_rule, PosteriorVarianceRule):
                return self.stopping_rule.should_stop(self._posterior_var_history)
            if isinstance(self.stopping_rule, PosteriorArgmaxRule):
                from .strategies.base import Posterior
                var = np.asarray(post[1], float) ** 2 if post[1] is not None else None
                if var is not None:
                    return self.stopping_rule.should_stop(
                        Posterior(mean=np.asarray(post[0], float), variance=var),
                        n_decisions=len(y))
        return False

    def _make_record(self, X, y, task_space, point, task_id, acq, rng, y_var=None):
        backend = getattr(self.strategy, "backend", None)
        post = None
        if backend is not None:
            try:
                post = backend.posterior(np.asarray(task_space.points, float))
            except Exception:
                post = None
        try:
            from .calibration import calibration_summary
            calibration = calibration_summary(X, y, self.strategy)
        except Exception:
            calibration = None
        return {
            "chosen_point": np.asarray(point, float).tolist(),
            "chosen_task_id": task_id,
            "candidate_coords": np.asarray(task_space.points, float).tolist(),
            "selection_values": np.asarray(acq, float).tolist(),
            "posterior_mean": np.asarray(post.mean, float).tolist() if post is not None else None,
            "posterior_variance": np.asarray(post.variance, float).tolist() if post is not None else None,
            "backend": getattr(backend, "state", lambda: {"backend": None})() if backend is not None else None,
            "selection_policy": getattr(self.strategy, "selection_policy_name", getattr(self.strategy, "name", None)),
            "observation_variances": np.asarray(y_var, float).tolist() if y_var is not None else None,
            "calibration": calibration,
            "n_observations": len(y),
            "wall_clock": time.time(),
        }
