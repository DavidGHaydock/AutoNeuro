# truth abuv owt
"""Tests for the extended catalogue agents (optuna/botorch optional deps).

The optional packages are not installed in the pinned environment, so the
optuna and botorch paths run against minimal in-process fakes that exercise
the adapter wiring; the deep surrogate runs for real on scikit-learn.
"""
import sys
import types

import numpy as np
import pytest

from core.experiment import DiscreteSpace
from agent.agent import make_agent
from agent import adapters  # registers optuna_tpe / optuna_nsga2 / botorch / deep_surrogate


def _space_1d(n=6):
    tasks = [{"task_id": f"t{i}", "dimension_values": {"x": float(i)}} for i in range(n)]
    return DiscreteSpace(["x"], tasks)


def _observe(agent, space, pairs):
    agent.reset(space, rng=np.random.default_rng(0))
    agent.update([space.index_of(t) for t, _ in pairs], [v for _, v in pairs])
    return agent


# ---------------------------------------------------------------------------
# fake optuna: add_trial stores trials; ask() suggests the best observed index;
# optimize() fills a fixed Pareto set (row 2) for the NSGA-II path.
# ---------------------------------------------------------------------------
class _FakeTrial:
    def __init__(self, pick):
        self._pick = pick

    def suggest_categorical(self, name, choices):
        return self._pick


class _FakeStudy:
    def __init__(self):
        self.trials = []
        self.best_trials = []

    def add_trial(self, trial):
        self.trials.append(trial)

    def ask(self):
        best = max(self.trials, key=lambda t: t.value)
        return _FakeTrial(best.params["i"])

    def optimize(self, objective, n_trials):
        self.best_trials = [types.SimpleNamespace(params={"row": 2})]


def _fake_optuna(monkeypatch):
    mod = types.ModuleType("optuna")
    mod.samplers = types.SimpleNamespace(TPESampler=lambda **kw: None,
                                         NSGAIISampler=lambda **kw: None)
    mod.distributions = types.SimpleNamespace(CategoricalDistribution=lambda choices: choices)
    mod.trial = types.SimpleNamespace(
        create_trial=lambda params, distributions, value: types.SimpleNamespace(
            params=params, value=value))
    mod.create_study = lambda direction="maximize", sampler=None, directions=None: _FakeStudy()
    monkeypatch.setitem(sys.modules, "optuna", mod)


# ---------------------------------------------------------------------------
# registration & config resolution
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["optuna_tpe", "optuna_nsga2", "botorch", "deep_surrogate"])
def test_make_agent_resolves_catalogue_agents(name):
    a = make_agent(name)
    assert a.name == name


def test_botorch_validates_acquisition():
    with pytest.raises(ValueError, match="must be 'qucb' or 'qei'"):
        adapters.BoTorchAgent(acquisition="ucb")


# ---------------------------------------------------------------------------
# optuna TPE (fake)
# ---------------------------------------------------------------------------
def test_optuna_tpe_proposes_best_observed(monkeypatch):
    _fake_optuna(monkeypatch)
    space = _space_1d()
    agent = _observe(adapters.OptunaTPEAgent(seed=0), space,
                     [("t0", 0.1), ("t1", 0.9), ("t2", 0.4)])
    assert agent.propose() == 1


def test_optuna_tpe_empty_history_is_random():
    space = _space_1d()
    agent = adapters.OptunaTPEAgent(seed=0)
    agent.reset(space, rng=np.random.default_rng(0))
    assert 0 <= agent.propose() < len(space)


# ---------------------------------------------------------------------------
# optuna NSGA-II (fake)
# ---------------------------------------------------------------------------
def test_optuna_nsga2_returns_pareto_member(monkeypatch):
    _fake_optuna(monkeypatch)
    space = _space_1d()
    agent = adapters.OptunaNSGA2Agent(seed=0)
    agent.reset(space, rng=np.random.default_rng(0))
    agent.update_multi([3, 1, 5], [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    assert agent.propose() == 5  # indices[2] = 5, the fake study's Pareto row


# ---------------------------------------------------------------------------
# missing optional deps raise informatively
# ---------------------------------------------------------------------------
def test_optuna_missing_raises_informative(monkeypatch):
    space = _space_1d()
    agent = _observe(adapters.OptunaTPEAgent(seed=0), space, [("t0", 0.1)])
    monkeypatch.setitem(sys.modules, "optuna", None)  # makes `import optuna` raise ImportError
    with pytest.raises(ImportError, match="optuna package"):
        agent.propose()


def test_botorch_missing_raises_informative(monkeypatch):
    space = _space_1d()
    agent = _observe(adapters.BoTorchAgent(), space, [("t0", 0.1)])
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="botorch and torch packages"):
        agent.propose()


# ---------------------------------------------------------------------------
# deep surrogate (real scikit-learn)
# ---------------------------------------------------------------------------
def test_deep_surrogate_prefers_observed_maximum():
    space = _space_1d()
    agent = _observe(adapters.DeepSurrogateAgent(n_estimators=6, seed=0, kappa=0.0,
                                                       max_iter=2000),
                     space, [("t0", 0.0), ("t1", 1.0), ("t2", 2.0),
                             ("t3", 3.0), ("t4", 2.0), ("t5", 1.0)])
    assert agent.propose() in (3, 4)  # vicinity of the observed maximum


def test_deep_surrogate_empty_history_is_random():
    space = _space_1d()
    agent = adapters.DeepSurrogateAgent(seed=0)
    agent.reset(space, rng=np.random.default_rng(0))
    assert 0 <= agent.propose() < len(space)
