"""Agents that choose the next task: fixed order, random, GP (UCB as in the paper, or EI) and bandits.

The paper's GP-UCB is kept as gp_ucb_decision so tests/test_exact_replay.py can check it against the
February runs. Agents get the full history every block because the GLM re-estimates every past block.
"""
from __future__ import annotations

import json
import os
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Dict, Sequence

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from core.experiment import DiscreteSpace


AGENTS: dict[str, type["Agent"]] = {}


class Agent(ABC):
    name: ClassVar[str] = ""
    summary: ClassVar[str] = ""
    param_choices: ClassVar[dict] = {}

    def __init__(self, **params):
        self.params = dict(params)
        self.space: DiscreteSpace | None = None
        self.rng: np.random.Generator | None = None
        self.indices = np.zeros(0, dtype=int)
        self.values = np.zeros(0, dtype=float)
        self.noise: np.ndarray | None = None
        self.noise_scale: np.ndarray | None = None
        self.X = np.zeros((0, 1), dtype=float)

    def reset(self, space: DiscreteSpace, rng: np.random.Generator | None = None) -> None:
        self.space = space
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.update([], [])

    def update(self, indices: Sequence[int], values: Sequence[float],
               noise: Sequence[float] | None = None, noise_scale: Sequence[float] | None = None) -> None:
        """The full history, oldest first."""
        self._require_reset()
        indices = np.asarray(indices, dtype=int).reshape(-1)
        values = np.asarray(values, dtype=float).reshape(-1)
        if len(indices) != len(values):
            raise ValueError(f"{len(indices)} indices but {len(values)} values")
        if len(indices) and (indices.min() < 0 or indices.max() >= len(self.space)):
            raise ValueError("index outside the space")
        self.indices, self.values = indices, values
        self.noise = None if noise is None else np.asarray(noise, dtype=float).reshape(-1)
        self.noise_scale = None if noise_scale is None else np.asarray(noise_scale, dtype=float).reshape(-1)
        self.X = (self.space.coordinates[indices] if len(indices)
                  else np.zeros((0, self.space.coordinates.shape[1])))

    @abstractmethod
    def propose(self) -> int: ...

    def state(self) -> dict:
        return {"agent": self.name, "n_observed": int(len(self.values))}

    def _require_reset(self) -> None:
        if self.space is None:
            raise RuntimeError(f"{type(self).__name__}.reset(space) must be called first")


def register_agent(cls: type[Agent]) -> type[Agent]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} needs a class attribute `name`")
    if cls.name in AGENTS:
        raise ValueError(f"agent name '{cls.name}' already registered by {AGENTS[cls.name].__name__}")
    AGENTS[cls.name] = cls
    return cls


def make_agent(name: str, **params) -> Agent:
    if name not in AGENTS:
        try:
            from agent import adapters  # noqa: F401  (registers the optional-dep catalogue agents)
        except ImportError:
            pass
    try:
        cls = AGENTS[name]
    except KeyError:
        raise KeyError(f"unknown agent '{name}'; available: {sorted(AGENTS)}") from None
    return cls(**params)


def available_agents() -> list[str]:
    return sorted(AGENTS)


@register_agent
class FixedSequenceAgent(Agent):
    """Cycle through a fixed order of task ids (default: the space's own order)."""
    name = "fixed_sequence"
    summary = "cycle through the tasks in order; no learning"

    def __init__(self, sequence: list[str] | None = None):
        super().__init__(sequence=sequence)
        self.sequence = sequence

    def propose(self) -> int:
        self._require_reset()
        order = self.sequence if self.sequence else self.space.task_ids
        task_id = order[len(self.values) % len(order)]
        return self.space.index_of(task_id)


@register_agent
class RandomAgent(Agent):
    name = "random"
    summary = "any task, uniformly"

    def propose(self) -> int:
        self._require_reset()
        return int(self.rng.integers(len(self.space)))


PAPER_GP_SETTINGS = dict(
    kappa0=50.0,
    kappa_heuristic="inv_log_decay",
    len_scale_init=1.0,
    len_scale_bounds=(0.1, 1.0),
    matern_nu=2.0,
    white_noise=0.1,
)
GP_FIT_KEYS = ("len_scale_init", "len_scale_bounds", "matern_nu", "white_noise")


def kappa_schedule(n_observations: int, kappa0: float, heuristic: str) -> float:
    """UCB exploration weight after n observations."""
    if heuristic == "inv_log_decay":
        return kappa0 / np.log(n_observations + 1)
    return kappa0


def normalise(y: np.ndarray) -> np.ndarray:
    std = np.std(y)
    if std == 0:
        return y - np.mean(y)
    return (y - np.mean(y)) / std


def fit_gp(X, y, *, len_scale_init, len_scale_bounds, matern_nu, white_noise, random_state=0, noise_variance=None,
           alpha_extra=None):
    """Fit the paper's GP to (X, y)."""
    X = np.asarray(X, dtype=float)
    X = X.reshape(len(X), -1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows but y has {len(y)} values")
    if len(y) == 0:
        raise ValueError("cannot fit a GP to no observations")
    matern = 1.0 * Matern(length_scale=len_scale_init, length_scale_bounds=tuple(len_scale_bounds), nu=matern_nu)
    y_normed = normalise(y)
    if noise_variance is None:
        kernel = WhiteKernel(noise_level=white_noise) + matern
        alpha = 1e-10 if alpha_extra is None else 1e-10 + np.asarray(alpha_extra, float).reshape(-1)
        gpr = GaussianProcessRegressor(kernel=kernel, alpha=alpha, random_state=random_state, normalize_y=False)
    else:
        nv = np.asarray(noise_variance, dtype=float).reshape(-1)
        if len(nv) != len(y):
            raise ValueError(f"{len(nv)} noise variances for {len(y)} observations")
        gpr = GaussianProcessRegressor(kernel=matern, alpha=nv, random_state=random_state, normalize_y=False)
    gpr.fit(X, y_normed)
    # the paper's warning: a learned length scale sitting on its bounds is
    # indicative of potential over- or under-fitting
    try:
        ls = np.atleast_1d(matern.length_scale)
        lo, hi = float(len_scale_bounds[0]), float(len_scale_bounds[1])
        eps = 0.01 * (hi - lo)
        if np.any(ls <= lo + eps) or np.any(ls >= hi - eps):
            import warnings
            warnings.warn(
                f"learned GP length scale {np.round(ls, 3)} reached its configured "
                f"bounds [{lo}, {hi}], indicative of potential over-fitting or "
                "under-fitting; consider widening the bounds.", UserWarning)
    except Exception:
        pass
    return gpr, y_normed


def gp_posterior(gpr, candidates, matern_nu) -> dict:
    """Posterior mean/std over candidates plus the fitted kernel, in the recorded-decision vocabulary."""
    candidates = np.asarray(candidates, dtype=float)
    candidates = candidates.reshape(len(candidates), -1)
    mu, sigma = gpr.predict(candidates, return_std=True)
    k = gpr.kernel_
    if hasattr(k, "k1") and hasattr(k.k1, "noise_level"):
        noise_level, matern = float(k.k1.noise_level), k.k2.k2
    else:
        noise_level, matern = float("nan"), k.k2
    return dict(
        mu=mu,
        sigma=sigma,
        theta=k.theta,
        theta_names=[h.name for h in k.hyperparameters],
        theta_bounds=k.bounds,
        length_scale=float(np.atleast_1d(matern.length_scale)[0]),
        noise_level=noise_level,
        nu=float(matern_nu),
        log_marginal_likelihood=float(gpr.log_marginal_likelihood_value_),
        gpr=gpr,
    )


def gp_ucb_decision(X, y, candidates, *, kappa0, kappa_heuristic, len_scale_init, len_scale_bounds,
                    matern_nu, white_noise, random_state=0):
    """Fit the GP to (X, y) and pick the candidate maximising mean + kappa * std."""
    gpr, y_normed = fit_gp(X, y, len_scale_init=len_scale_init, len_scale_bounds=len_scale_bounds,
                           matern_nu=matern_nu, white_noise=white_noise, random_state=random_state)
    candidates = np.asarray(candidates, dtype=float)
    candidates = candidates.reshape(len(candidates), -1)
    info = gp_posterior(gpr, candidates, matern_nu)
    kappa = kappa_schedule(len(y_normed), kappa0, kappa_heuristic)
    acq = info["mu"] + info["sigma"] * kappa
    idx = int(np.argmax(acq))
    info.update(kappa=float(kappa), y_normed=y_normed, acq=acq, continuous_point=candidates[idx])
    return idx, info


ACQUISITIONS = ("ucb", "ei", "variance", "ivr")
NOISE_MODES = ("fitted", "given")
AUTO_BOUNDS_LOWER = 0.8
AUTO_BOUNDS_UPPER = 4.0

PAPER_AGENT = ("gp", {"acquisition": "ucb", **PAPER_GP_SETTINGS})


def _jsonable(info: dict) -> dict:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items() if k != "gpr"}


@register_agent
class GPAgent(Agent):
    """GP over the task space. acquisition: ucb (paper), ei, or variance / ivr for mapping the space."""
    name = "gp"
    summary = "Gaussian process over the space; acquisition ucb or ei"
    param_choices = {"acquisition": ACQUISITIONS, "noise": ("fitted", "given"), "len_scale_bounds": ("fixed", "auto"),
                     "kappa_heuristic": ("inv_log_decay", "constant")}

    def __init__(self, acquisition: str = "ucb", kappa0: float = PAPER_GP_SETTINGS["kappa0"],
                 kappa_heuristic: str = PAPER_GP_SETTINGS["kappa_heuristic"], xi: float = 0.01,
                 noise: str = "fitted", window: int | None = None, forget: float = 0.0, time_scale: float | None = None,
                 **kernel_settings):
        if acquisition not in ACQUISITIONS:
            raise ValueError(f"acquisition must be one of {ACQUISITIONS}, not {acquisition!r}")
        if noise not in NOISE_MODES:
            raise ValueError(f"noise must be one of {NOISE_MODES}, not {noise!r}")
        self.noise_mode = noise
        unknown = set(kernel_settings) - set(GP_FIT_KEYS)
        if unknown:
            raise TypeError(f"gp does not take {sorted(unknown)}")
        if kernel_settings.get("len_scale_bounds") in ("fixed", "paper"):
            kernel_settings = {k: v for k, v in kernel_settings.items() if k != "len_scale_bounds"}
        self.acquisition = acquisition
        self.kappa0 = float(kappa0)
        self.kappa_heuristic = kappa_heuristic
        self.xi = float(xi)
        self.window = None if window in (None, 0, "") else int(window)
        self.forget = float(forget or 0.0)
        self.time_scale = None if time_scale in (None, 0, "") else float(time_scale)
        if self.forget < 0 or (self.window is not None and self.window < 1) or (self.time_scale is not None and self.time_scale <= 0):
            raise ValueError("window must be >= 1, forget >= 0, time_scale > 0")
        self.kernel_settings = {k: PAPER_GP_SETTINGS[k] for k in GP_FIT_KEYS} | kernel_settings
        super().__init__(acquisition=acquisition, kappa0=self.kappa0, kappa_heuristic=kappa_heuristic,
                         xi=self.xi, noise=noise, window=self.window, forget=self.forget, time_scale=self.time_scale,
                         **self.kernel_settings)
        self._last: dict | None = None

    def reset(self, space, rng=None):
        super().reset(space, rng)
        if self.params.get("len_scale_bounds") == "auto":
            d = space.nearest_neighbour_distance()
            self.kernel_settings["len_scale_bounds"] = (AUTO_BOUNDS_LOWER * d, AUTO_BOUNDS_UPPER * d)

    @property
    def settings(self) -> dict:
        return {"kappa0": self.kappa0, "kappa_heuristic": self.kappa_heuristic, **self.kernel_settings}

    def propose(self) -> int:
        self._require_reset()
        n = len(self.values)
        pos = np.arange(n)
        if self.window is not None and n > self.window:
            pos = pos[-self.window:]
        X, y = self.X[pos], self.values[pos]
        ages = (n - 1) - pos
        scale = np.ones(len(pos))
        if self.noise_scale is not None and len(self.noise_scale) == n:
            scale = scale * self.noise_scale[pos]
        if self.forget:
            scale = scale * (1.0 + self.forget) ** ages
        candidates = np.asarray(self.space.coordinates, float)
        if self.time_scale is not None:
            X = np.column_stack([X, pos / self.time_scale])
            candidates = np.column_stack([candidates, np.full(len(candidates), n / self.time_scale)])
        noise_variance, alpha_extra, mode_used = None, None, "fitted"
        if self.noise_mode == "given" and self.noise is not None and len(self.noise) == n:
            std = float(np.std(self.values)) or 1.0
            noise_variance = (np.asarray(self.noise, float)[pos] / std) ** 2 * scale ** 2
            mode_used = "given"
        elif np.any(scale != 1.0):
            alpha_extra = self.kernel_settings["white_noise"] * np.clip(scale ** 2 - 1.0, 0.0, None)
        gpr, y_normed = fit_gp(X, y, **self.kernel_settings, noise_variance=noise_variance, alpha_extra=alpha_extra)
        info = gp_posterior(gpr, candidates, self.kernel_settings["matern_nu"])
        mu, sigma = info["mu"], info["sigma"]
        if self.acquisition == "ucb":
            kappa = kappa_schedule(len(y_normed), self.kappa0, self.kappa_heuristic)
            acq = mu + sigma * kappa
            extra = {"acquisition": "UCB", "kappa": float(kappa)}
        elif self.acquisition == "ei":
            best = float(np.max(y_normed))
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (mu - best - self.xi) / sigma
                acq = (mu - best - self.xi) * norm.cdf(z) + sigma * norm.pdf(z)
            acq = np.where(sigma > 1e-12, acq, 0.0)
            extra = {"acquisition": "EI", "xi": self.xi}
        elif self.acquisition == "variance":
            acq = sigma
            extra = {"acquisition": "VARIANCE"}
        else:
            _, cov = gpr.predict(candidates, return_cov=True)
            noise_lvl = info["noise_level"] if np.isfinite(info["noise_level"]) else float(np.mean(noise_variance)) if noise_variance is not None else 0.0
            acq = (cov ** 2).sum(axis=0) / (np.diag(cov) + noise_lvl + 1e-12)
            extra = {"acquisition": "IVR"}
        idx = int(np.argmax(acq))
        self._last = {**_jsonable(info), **extra, "noise_mode_used": mode_used,
                      "acq": acq.tolist(), "y_normed": y_normed.tolist(),
                      "n_used": int(len(pos)), "window": self.window, "forget": self.forget, "time_scale": self.time_scale,
                      "noise_scale_used": scale.tolist() if np.any(scale != 1.0) else None,
                      "continuous_point": self.space.coordinates[idx].tolist(),
                      "chosen_index": idx, "chosen_task_id": self.space.task_ids[idx]}
        return idx

    def state(self) -> dict:
        return {**super().state(), **(self._last or {})}


POLICIES = ("ucb1", "thompson")


def arm_statistics(indices, values, n_arms: int):
    indices = np.asarray(indices, dtype=int)
    values = np.asarray(values, dtype=float)
    if len(indices):
        counts = np.bincount(indices, minlength=n_arms).astype(int)
        sums = np.bincount(indices, weights=values, minlength=n_arms)
    else:
        counts = np.zeros(n_arms, int)
        sums = np.zeros(n_arms)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return counts, means


def _first_unvisited(counts: np.ndarray) -> int | None:
    zero = np.where(counts == 0)[0]
    return int(zero[0]) if len(zero) else None


@register_agent
class BanditAgent(Agent):
    """One arm per task, ucb1 or thompson. min_visits stops one noisy block retiring an arm."""
    name = "bandit"
    summary = "one arm per task, no model between arms; policy ucb1 or thompson"
    param_choices = {"policy": ("ucb1", "thompson")}

    def __init__(self, policy: str = "ucb1", c: float = 1.0, prior_sd: float = 10.0,
                 noise_sd: float | None = None, min_visits: int = 1):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, not {policy!r}")
        if int(min_visits) < 1:
            raise ValueError("min_visits must be >= 1")
        super().__init__(policy=policy, c=c, prior_sd=prior_sd, noise_sd=noise_sd, min_visits=int(min_visits))
        self.policy = policy
        self.c = float(c)
        self.prior_sd = float(prior_sd)
        self.noise_sd = None if noise_sd is None else float(noise_sd)
        self.min_visits = int(min_visits)
        self._last: dict = {}

    def propose(self) -> int:
        self._require_reset()
        n_arms = len(self.space)
        counts, _ = arm_statistics(self.indices, self.values, n_arms)
        first = _first_unvisited(counts)
        if first is not None:
            self._last = {"acquisition": self.policy, "chosen_index": first, "reason": "unvisited arm", "counts": counts.tolist()}
            return first
        if counts.min() < self.min_visits:
            idx = int(np.argmin(counts))
            self._last = {"acquisition": self.policy, "chosen_index": idx, "reason": f"fewer than min_visits={self.min_visits}", "counts": counts.tolist()}
            return idx
        values_std = normalise(self.values)
        idx = self._ucb1(values_std, counts) if self.policy == "ucb1" else self._thompson(values_std, counts)
        self._last["chosen_index"] = idx
        return idx

    def _ucb1(self, values_std, counts) -> int:
        _, means = arm_statistics(self.indices, values_std, len(counts))
        bonus = self.c * np.sqrt(2.0 * np.log(len(values_std)) / counts)
        score = means + bonus
        idx = int(np.argmax(score))
        self._last = {"acquisition": "UCB1", "means": means.tolist(), "counts": counts.tolist(),
                      "bonus": bonus.tolist(), "acq": score.tolist()}
        return idx

    def _estimate_noise_sd(self, values_std, counts) -> float:
        if self.noise_sd is not None:
            return self.noise_sd
        _, means = arm_statistics(self.indices, values_std, len(counts))
        resid = values_std - means[self.indices]
        n_resid = int(np.sum(counts[counts > 1] - 1))
        if n_resid < 2:
            return 1.0
        return float(max(np.sqrt(np.sum(resid ** 2) / n_resid), 1e-3))

    def _thompson(self, values_std, counts) -> int:
        sd = self._estimate_noise_sd(values_std, counts)
        sums = np.bincount(self.indices, weights=values_std, minlength=len(counts))
        precision = 1.0 / self.prior_sd ** 2 + counts / sd ** 2
        post_mean = (sums / sd ** 2) / precision
        post_sd = 1.0 / np.sqrt(precision)
        sample = self.rng.normal(post_mean, post_sd)
        idx = int(np.argmax(sample))
        self._last = {"acquisition": "Thompson", "post_mean": post_mean.tolist(), "post_sd": post_sd.tolist(),
                      "noise_sd": sd, "sample": sample.tolist(), "counts": counts.tolist()}
        return idx

    def state(self) -> dict:
        return {**super().state(), **self._last}


_UCB_SAVE_KEYS = ("theta", "theta_names", "theta_bounds", "length_scale", "noise_level", "nu",
                  "log_marginal_likelihood", "kappa", "acq", "mu", "sigma", "continuous_point", "y_normed")


class ScannerAgent:
    """Used by core/main.py: burn-in list first, then the agent named in the config."""

    def __init__(self):
        from core.config import config
        from utils.logging_utils import setup_logging_for_component
        self.logger = setup_logging_for_component("Agent")
        self.config = config

        if getattr(config, "burn_in_tasks", None):
            self.burn_in_list = list(config.burn_in_tasks)
            self.logger.info(f"Burn-in list from run config: {self.burn_in_list}")
        else:
            self.logger.info(f"Loading burn-in list from {config.initial_samples_path}")
            with open(config.initial_samples_path, "r") as f:
                data = json.load(f)
            # Handle both {"tasks": [...]} and [...] formats
            self.burn_in_list = data.get("tasks", data) if isinstance(data, dict) else data

        self.impl = make_agent(config.agent_name, **config.agent_params)
        self._space: DiscreteSpace | None = None
        self._prior = None
        self.logger.info(f"Agent implementation: {self.impl.name} {self.impl.params}")

    # -------------------------------------------------------------
    # Burn-in random selection function
    # -------------------------------------------------------------

    def select_random_task(self, task_space) -> Dict[str, Any]:
        """Select a pseudo-random task from the task space. Returns the full task dictionary."""
        if not task_space or 'tasks' not in task_space or not task_space['tasks']:
            raise ValueError("Task space is empty or missing 'tasks' key")
        available_tasks = [t for t in task_space['tasks'] if (t.get('variant_id') or t.get('task_id'))]
        if not available_tasks:
            raise ValueError("No unused tasks available for selection")
        return random.choice(available_tasks)

    # -------------------------------------------------------------
    # Task selection
    # -------------------------------------------------------------

    def choose_next_task(self, X, y, task_space, burn_in_flag, save_path, noise=None, noise_scale=None, exclude=None):

        if burn_in_flag:
            if self.burn_in_list:
                task_id = self.burn_in_list.pop(0)
                self.logger.info(f"[MAIN] 🔥 Burn-in task from list: {task_id}")
            else:
                task_id = self.select_random_task(task_space).get("task_id")
                self.logger.info(f"[MAIN] 🔥 Burn-in random task: {task_id}")
            return task_id

        if self._space is None:
            self._space = DiscreteSpace.from_dict(task_space)
            self.impl.reset(self._space)
            folder = getattr(self.config, "warm_start_folder", None)
            if folder:
                path = folder if os.path.isabs(folder) else os.path.join(self.config.base_dir, "results", folder)
                from utils.saving_utils import load_warm_start
                self._prior = load_warm_start(path, self._space)
                self.logger.info(f"[MAIN] Warm start: {len(self._prior[0])} blocks from {folder}")

        indices = np.asarray([self._space.index_of(self._space.task_at(c)) for c in X], int)
        values = np.asarray(y, float).reshape(-1)
        noise_arr = None if noise is None else np.asarray(noise, float).reshape(-1)
        scale = np.ones(len(values)) if noise_scale is None else np.asarray(noise_scale, float).reshape(-1)
        if exclude is not None and len(exclude) == len(values):
            keep = ~np.asarray(exclude, bool)
            indices, values, scale = indices[keep], values[keep], scale[keep]
            if noise_arr is not None and len(noise_arr) == len(keep):
                noise_arr = noise_arr[keep]
        if self._prior is not None and len(self._prior[0]):
            p_idx, p_val = self._prior
            p_scale = np.full(len(p_idx), float(getattr(self.config, "warm_start_noise_scale", 2.0)))
            indices = np.concatenate([p_idx, indices]); values = np.concatenate([p_val, values])
            scale = np.concatenate([p_scale, scale])
            if noise_arr is not None:
                noise_arr = np.concatenate([np.full(len(p_idx), float(np.mean(noise_arr)) if len(noise_arr) else 1.0), noise_arr])
        if len(values) == 0:
            task_id = self.select_random_task(task_space).get("task_id")
            self.logger.info(f"[MAIN] 🤖 No observations yet: random task {task_id}")
            return task_id
        self.impl.update(indices, values, noise=noise_arr, noise_scale=scale if np.any(scale != 1.0) else None)
        idx = self.impl.propose()
        task_id = self._space.task_ids[idx]
        self.logger.info(f"[MAIN] 🤖 Agent chose task: {task_id}")

        self._save_decision(len(X), task_id, save_path)
        return task_id

    def _save_decision(self, block_id: int, task_id: str, save_path) -> None:
        from utils.saving_utils import save_agent_decision
        st = self.impl.state()
        if st.get("acquisition") == "UCB":
            info = {k: (np.asarray(st[k]) if isinstance(st[k], list) else st[k]) for k in _UCB_SAVE_KEYS}
            info["theta_names"] = list(st["theta_names"])
            info["gpr"] = None
            save_agent_decision(block_id=block_id, info=info, task_id=task_id, folder=save_path)
        else:
            debug_folder = Path(save_path) / "agent_decision_debug"
            debug_folder.mkdir(parents=True, exist_ok=True)
            with open(debug_folder / f"agent_decision_block{block_id}.json", "w") as f:
                json.dump({"agent_state": st, "optimum": {"discrete_task_id": task_id}}, f, indent=2)
