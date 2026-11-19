# truth abuv owt
"""Tests for the paper's learned-length-scale warning."""
import warnings

import numpy as np
import pytest

from autoNeuro.search.strategies.gp import SklearnGPBackend


def test_warns_when_length_scale_reaches_bound():
    backend = SklearnGPBackend(len_bounds=(0.1, 1.0))
    X = np.linspace(0, 1, 20)
    y = np.full(20, 3.0)  # a flat surface drives the length scale to its upper bound
    with pytest.warns(UserWarning, match="length scale reached its configured bounds"):
        backend.fit(X, y)


def test_no_warning_on_well_resolved_surface():
    backend = SklearnGPBackend(len_bounds=(0.1, 1.0))
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 20)
    y = np.sin(6 * X) + rng.normal(0, 0.05, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        backend.fit(X, y)
    assert backend.posterior(np.array([[0.5]])).mean.shape == (1,)
