import numpy as np
from autoNeuro.search.strategies.gp import UCBPolicy
from autoNeuro.search.strategies.policies import EIPolicy, ThompsonPolicy, BALDPolicy, KnowledgeGradientPolicy, MESPolicy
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


def test_kg_prefers_high_variance_when_means_equal():
    post = Posterior(mean=np.zeros(3), variance=np.array([1.0, 10.0, 100.0]))
    kg = KnowledgeGradientPolicy().score(post)
    assert np.argmax(kg) == 2
    assert np.all(kg >= 0) and np.all(np.isfinite(kg))


def test_kg_with_covariance_uses_joint_update():
    # covariance coupling: observing the high-variance point also updates its
    # correlated neighbours, which must not lower the score below the marginal case
    post = Posterior(mean=np.zeros(2), variance=np.array([1.0, 1.0]))
    cov = np.array([[1.0, 0.9], [0.9, 1.0]])
    kg_coupled = KnowledgeGradientPolicy().score(post, obs_variance=np.ones(2), cov=cov)
    kg_marginal = KnowledgeGradientPolicy().score(post)
    assert np.all(kg_coupled >= 0) and np.all(np.isfinite(kg_coupled))
    assert kg_coupled.sum() >= kg_marginal.sum() - 1e-12


def test_kg_deterministic():
    post = Posterior(mean=np.array([0.0, 0.5, 1.0]), variance=np.array([1.0, 0.5, 0.1]))
    kg1 = KnowledgeGradientPolicy().score(post)
    kg2 = KnowledgeGradientPolicy().score(post)
    assert np.array_equal(kg1, kg2)


def test_kg_ignores_extra_kwargs_on_other_policies():
    # policies must accept the lookahead kwargs without error (interface compat)
    post = Posterior(mean=np.zeros(2), variance=np.ones(2))
    EI = EIPolicy().score(post, obs_variance=np.ones(2), cov=np.eye(2))
    assert np.all(np.isfinite(EI))

def test_mes_prefers_high_variance_when_means_equal():
    post = Posterior(mean=np.zeros(3), variance=np.array([1.0, 10.0, 100.0]))
    mes = MESPolicy().score(post)
    assert np.argmax(mes) == 2
    assert np.all(mes >= 0) and np.all(np.isfinite(mes))


def test_mes_prefers_max_when_variances_equal():
    post = Posterior(mean=np.array([0.0, 1.0, 2.0]), variance=np.full(3, 0.1))
    mes = MESPolicy().score(post)
    assert np.argmax(mes) == 2


def test_mes_deterministic():
    post = Posterior(mean=np.array([0.0, 0.5, 1.0]), variance=np.array([1.0, 0.5, 0.1]))
    mes1 = MESPolicy().score(post)
    mes2 = MESPolicy().score(post)
    assert np.array_equal(mes1, mes2)


def test_mes_steps_advance_the_sampler():
    post = Posterior(mean=np.zeros(4), variance=np.ones(4))
    s0 = MESPolicy().score(post, step=0)
    s1 = MESPolicy().score(post, step=1)
    assert not np.array_equal(s0, s1)


def test_mes_ignores_lookahead_kwargs():
    post = Posterior(mean=np.zeros(2), variance=np.ones(2))
    mes = MESPolicy().score(post, obs_variance=np.ones(2), cov=np.eye(2))
    assert np.all(np.isfinite(mes))

