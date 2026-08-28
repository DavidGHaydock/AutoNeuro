"""Optuna-based strategies (TPE single-objective; NSGA-II multi-objective)."""
import numpy as np
from .base import SearchStrategy


class OptunaTPEStrategy(SearchStrategy):
    name = "optuna_tpe"

    def __init__(self, seed=0):
        super().__init__(backend=None, selection_policy=None, name="optuna_tpe")  # no surrogate; proposes directly
        self.seed = seed

    def select_next(self, X, y, task_space, rng=None, y_var=None):
        import optuna
        grid = np.asarray(task_space.points, float)
        y = np.asarray(y, float)
        dist = optuna.distributions.CategoricalDistribution(list(range(len(grid))))
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=self.seed))
        for i in range(len(y)):
            study.add_trial(optuna.trial.create_trial(
                params={"i": int(np.argmin(np.sum((grid - np.asarray(X)[i]) ** 2, axis=-1)))},
                distributions={"i": dist}, value=-float(y[i])))
        trial = study.ask()
        i = trial.suggest_categorical("i", list(range(len(grid))))
        return grid[i], np.zeros(len(grid))


class OptunaNSGA2Strategy(SearchStrategy):
    name = "optuna_nsga2"

    def __init__(self, seed=0, n_trials=100, population_size=20):
        super().__init__(backend=None, selection_policy=None, name="optuna_nsga2")
        self.seed = seed
        self.n_trials = n_trials
        self.population_size = population_size

    def select_next_multi(self, Y, task_space, rng=None):
        import optuna
        grid = np.asarray(task_space.points, float)
        n_obj = Y.shape[1]
        study = optuna.create_study(directions=["maximize"] * n_obj,
                                    sampler=optuna.samplers.NSGAIISampler(seed=self.seed,
                                                                          population_size=self.population_size))

        def objective(trial):
            i = trial.suggest_categorical("i", list(range(len(grid))))
            return tuple(float(Y[min(i, len(Y) - 1), j]) for j in range(n_obj))

        study.optimize(objective, n_trials=self.n_trials)
        pareto_idx = sorted({int(t.params["i"]) for t in study.best_trials})
        return grid[pareto_idx], pareto_idx
