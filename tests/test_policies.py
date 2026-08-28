import numpy as np
from autoNeuro.search.strategies.gp import UCBPolicy
from autoNeuro.search.strategies.policies import EIPolicy, ThompsonPolicy, BALDPolicy
from autoNeuro.search.strategies.base import Posterior


def test_ucb_explores_uncertain():
    post = Posterior(mean=np.array([0.0, 0.0, 1.0]), variance=np.array([1.0, 0.01, 0.01]))
    acq = UCBPolicy(schedule="static", kappa0=5.0).score(post)
    assert np.argmax(acq) == 0  # uncertainty dominates


def test_thompson_samples_posterior():
    post = Posterior(mean=np.zeros(3), variance=np.ones(3))
    draws = np.array([ThompsonPolicy(seed=s).score(post) for s in range(50)])
    assert draws.std() > 0.3  # draws vary around the posterior


def test_bald_equals_variance():
    post = Posterior(mean=np.zeros(4), variance=np.array([0.1, 0.5, 0.2, 0.9]))
    assert np.allclose(BALDPolicy().score(post), post.variance)
