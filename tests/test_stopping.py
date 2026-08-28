from autoNeuro.search.stopping import StableArgmaxRule, PosteriorVarianceRule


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
