import numpy as np

from autoNeuro.search.stopping import StableArgmaxRule, PosteriorVarianceRule, PosteriorArgmaxRule, get_stopping_rule
from autoNeuro.search.strategies.base import Posterior
from autoNeuro.core.config import Config
from autoNeuro.search import SearchModule


def test_stable_argmax():
    rule = StableArgmaxRule(k=3)
    assert not rule.should_stop([1, 1])
    assert not rule.should_stop([1, 1, 1, 1][:2])
    assert rule.should_stop([1, 1, 1])
    assert rule.should_stop([1, 2, 2, 2])


def test_posterior_variance():
    rule = PosteriorVarianceRule(frac=0.1, min_decisions=3)
    vars_ = [[10.0], [10.0], [10.0], [5.0], [0.5]]
    assert not rule.should_stop(vars_[:3])
    assert rule.should_stop(vars_)


def test_posterior_argmax_rule():
    rule = PosteriorArgmaxRule(delta=0.05, min_decisions=1, n_samples=2000, seed=0)
    clear = Posterior(mean=np.array([0.0, 0.0, 10.0]), variance=np.ones(3))
    assert rule.should_stop(clear, n_decisions=10)
    flat = Posterior(mean=np.array([0.0, 0.0, 0.05]), variance=np.ones(3))
    assert not rule.should_stop(flat, n_decisions=10)


def test_posterior_argmax_min_decisions():
    rule = PosteriorArgmaxRule(delta=0.05, min_decisions=5, n_samples=2000, seed=0)
    clear = Posterior(mean=np.array([0.0, 0.0, 10.0]), variance=np.ones(3))
    assert not rule.should_stop(clear, n_decisions=2)


def test_stopping_registry_posterior_argmax():
    rule = get_stopping_rule("posterior_argmax", delta=0.1)
    assert isinstance(rule, PosteriorArgmaxRule)
    assert rule.delta == 0.1


def test_search_module_posterior_argmax_stopping(ts):
    cfg = Config(search_strategy="gp_ucb",
                 stopping_rule="posterior_argmax",
                 stopping_kwargs={"delta": 0.05, "min_decisions": 3})
    sm = SearchModule(cfg)
    # strong contrast across tasks, every task visited -> posterior argmax is
    # essentially certain (the rule must NOT stop while a task remains unexplored)
    X = [-1.0, -0.5, 0.0, 0.5, 1.0, 0.5, 0.5]
    y = [-3.0, -2.0, -1.0, 5.0, -4.0, 5.0, 5.0]
    assert sm.should_stop(X, y, ts)
    # flat, uninformative data -> no task is a confident argmax
    X2 = [float(p[0]) for p in ts.points]
    assert not sm.should_stop(X2, [0.0] * len(X2), ts)
