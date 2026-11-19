# truth abuv owt
"""The paper's extended search catalogue as Agent plugins (optional dependencies).

Registered alongside the core agents so make_agent can build them from the same
config registry (Materials & Methods, modularity section): Optuna tree-structured
Parzen estimators and NSGA-II multi-objective selection (optuna, optional),
BoTorch single-task GP backends with qUCB/qEI selection (botorch + torch,
optional), and a bootstrap-ensemble MLP deep surrogate (scikit-learn, already a
dependency). Imports of the optional packages are lazy; each raises an
informative ImportError naming the missing package.
"""
import numpy as np

from agent.agent import Agent, register_agent


def _require_optuna():
    try:
        import optuna
        return optuna
    except ImportError as exc:
        raise ImportError(
            "this agent needs the optuna package (pip install optuna); the "
            "remaining catalogue agents work without it") from exc


def _require_botorch():
    try:
        import torch
        import botorch
        return torch, botorch
    except ImportError as exc:
        raise ImportError(
            "this agent needs the botorch and torch packages (pip install "
            "botorch); the remaining catalogue agents work without them") from exc


@register_agent
class OptunaTPEAgent(Agent):
    """Tree-structured Parzen estimator over the discrete grid (Optuna TPE)."""
    name = "optuna_tpe"
    summary = "Optuna tree-structured Parzen estimator over the task grid"
    param_choices = {"seed": (0,)}

    def __init__(self, seed: int = 0):
        super().__init__(seed=seed)
        self.seed = int(seed)

    def propose(self) -> int:
        self._require_reset()
        n = len(self.space)
        if not len(self.values):
            return int(self.rng.integers(n))
        optuna = _require_optuna()
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=self.seed))
        dist = optuna.distributions.CategoricalDistribution(list(range(n)))
        for i, v in zip(self.indices, self.values):
            study.add_trial(optuna.trial.create_trial(
                params={"i": int(i)}, distributions={"i": dist}, value=float(v)))
        trial = study.ask()
        return int(trial.suggest_categorical("i", list(range(n))))


@register_agent
class OptunaNSGA2Agent(Agent):
    """NSGA-II multi-objective selection over the discrete grid.

    The single-objective update() treats the values as one objective; feed
    several metric columns at once through update_multi(indices, values_2d).
    propose() returns the grid index of the Pareto member with the best mean
    rank across objectives.
    """
    name = "optuna_nsga2"
    summary = "Optuna NSGA-II multi-objective selection over the task grid"
    param_choices = {"seed": (0,)}

    def __init__(self, seed: int = 0, n_objectives: int = 2,
                 population_size: int = 20, n_trials: int = 100):
        super().__init__(seed=seed, n_objectives=n_objectives,
                         population_size=population_size, n_trials=n_trials)
        self.seed = int(seed)
        self.n_objectives = int(n_objectives)
        self.population_size = int(population_size)
        self.n_trials = int(n_trials)
        self.Y_multi = np.zeros((0, self.n_objectives), float)

    def update(self, indices, values, noise=None, noise_scale=None):
        super().update(indices, values, noise, noise_scale)
        self.Y_multi = np.asarray(values, float).reshape(-1, 1)

    def update_multi(self, indices, values_2d):
        self._require_reset()
        values_2d = np.asarray(values_2d, float)
        if values_2d.ndim == 1:
            values_2d = values_2d.reshape(-1, 1)
        super().update(indices, values_2d[:, 0])
        self.Y_multi = values_2d

    def propose(self) -> int:
        self._require_reset()
        n = len(self.space)
        if not len(self.Y_multi):
            return int(self.rng.integers(n))
        optuna = _require_optuna()
        k = self.Y_multi.shape[1]
        study = optuna.create_study(
            directions=["maximize"] * k,
            sampler=optuna.samplers.NSGAIISampler(seed=self.seed,
                                                  population_size=self.population_size))

        def objective(trial):
            row = trial.suggest_categorical("row", list(range(len(self.Y_multi))))
            return tuple(float(v) for v in self.Y_multi[row])

        study.optimize(objective, n_trials=self.n_trials)
        pareto = sorted({int(t.params["row"]) for t in study.best_trials})
        if not pareto:
            return int(self.rng.integers(n))
        ranks = np.zeros((len(pareto), k))
        for j in range(k):
            order = np.argsort(np.argsort(self.Y_multi[:, j]))
            ranks[:, j] = [order[r] for r in pareto]
        best_row = pareto[int(np.argmax(ranks.mean(axis=1)))]
        return int(self.indices[best_row])


@register_agent
class BoTorchAgent(Agent):
    """BoTorch single-task GP with qUCB or qEI selection over the grid.

    fixed_noise=True switches to a FixedNoiseGP fed by the per-observation
    noise passed through update() (falls back to a fitted-noise SingleTaskGP
    when no noise history is available).
    """
    name = "botorch"
    summary = "BoTorch single-task GP backend, qUCB or qEI selection"
    param_choices = {"acquisition": ("qucb", "qei")}

    def __init__(self, acquisition: str = "qucb", seed: int = 0, fixed_noise: bool = False):
        if acquisition not in ("qucb", "qei"):
            raise ValueError(f"acquisition must be 'qucb' or 'qei', not {acquisition!r}")
        super().__init__(acquisition=acquisition, seed=seed, fixed_noise=fixed_noise)
        self.acquisition = acquisition
        self.seed = int(seed)
        self.fixed_noise = bool(fixed_noise)

    def propose(self) -> int:
        self._require_reset()
        n = len(self.space)
        if not len(self.values):
            return int(self.rng.integers(n))
        torch, _botorch = _require_botorch()
        from botorch.models import SingleTaskGP, FixedNoiseGP
        from botorch.fit import fit_gpytorch_mll
        from gpytorch.mlls import ExactMarginalLogLikelihood
        from botorch.acquisition import qUpperConfidenceBound, qExpectedImprovement
        from botorch.optim import optimize_acqf_discrete

        train_X = torch.tensor(self.X, dtype=torch.double)
        train_Y = torch.tensor(self.values, dtype=torch.double).reshape(-1, 1)
        mean, sd = train_Y.mean(), train_Y.std()
        train_Y = (train_Y - mean) / (sd if sd > 0 else 1.0)
        if self.fixed_noise and self.noise is not None and len(self.noise) == len(self.values):
            noise = torch.tensor(self.noise, dtype=torch.double).reshape(-1, 1)
            noise = (noise / (sd * sd)) if sd > 0 else noise
            model = FixedNoiseGP(train_X, train_Y, noise.clamp_min(1e-6))
        else:
            model = SingleTaskGP(train_X, train_Y)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        acqf = (qUpperConfidenceBound(model, beta=0.1) if self.acquisition == "qucb"
                else qExpectedImprovement(model, best_f=train_Y.max()))
        grid = torch.tensor(self.space.coordinates, dtype=torch.double)
        with torch.no_grad():
            idx = optimize_acqf_discrete(acqf, q=1, choices=grid)[0]
        return int(idx[0])


@register_agent
class DeepSurrogateAgent(Agent):
    """Bootstrap-ensemble MLP surrogate with UCB selection (the Discussion's
    deep-learning surrogate slot; scikit-learn, no extra dependency)."""
    name = "deep_surrogate"
    summary = "bootstrap-ensemble MLP surrogate with UCB selection"
    param_choices = {"seed": (0,)}

    def __init__(self, n_estimators: int = 8, hidden: tuple = (16, 16),
                 seed: int = 0, kappa: float = 1.0, max_iter: int = 500):
        super().__init__(n_estimators=n_estimators, hidden=hidden, seed=seed,
                         kappa=kappa, max_iter=max_iter)
        self.n_estimators = int(n_estimators)
        self.hidden = tuple(int(h) for h in hidden)
        self.seed = int(seed)
        self.kappa = float(kappa)
        self.max_iter = int(max_iter)

    def propose(self) -> int:
        self._require_reset()
        n = len(self.space)
        if not len(self.values):
            return int(self.rng.integers(n))
        from sklearn.neural_network import MLPRegressor
        grid = np.asarray(self.space.coordinates, float)
        centre = grid.mean(axis=0)
        scale = grid.std(axis=0) + 1e-9
        Xn = (self.X - centre) / scale
        grid_n = (grid - centre) / scale
        y = self.values
        preds = np.zeros((n, self.n_estimators))
        rng = np.random.default_rng(self.seed + len(y))
        for e in range(self.n_estimators):
            boot = rng.integers(0, len(y), len(y))
            mlp = MLPRegressor(hidden_layer_sizes=self.hidden, max_iter=self.max_iter,
                               random_state=self.seed + e)
            mlp.fit(Xn[boot], y[boot])
            preds[:, e] = mlp.predict(grid_n)
        score = preds.mean(axis=1) + self.kappa * preds.std(axis=1)
        return int(np.argmax(score))
