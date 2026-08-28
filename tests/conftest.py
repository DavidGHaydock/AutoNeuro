import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GRID = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


def surface(x):
    return 1.5 - 1.2 * (x - 1.0) ** 2


@pytest.fixture
def grid():
    return GRID


@pytest.fixture
def ts():
    from autoNeuro.core.task_space import DiscreteTaskSpace
    return DiscreteTaskSpace(points=GRID, task_ids=["fast_tap", "slow_tap", "rest",
                                                    "low_opac_checker", "high_opac_checker"])


@pytest.fixture
def seeded_data():
    rng = np.random.default_rng(0)
    X = list(GRID[rng.choice(len(GRID), size=5, replace=False)])
    y = [surface(x) + rng.normal(0, 1.2) for x in X]
    return X, y


def full_design(n_vols=80, B=5):
    """Design with the online-style column layout: B task + const + poly2 + motion6 + wm + csf."""
    rng = np.random.default_rng(1)
    X_task = np.zeros((n_vols, B))
    for b in range(B):
        start = 10 + b * 14
        h = np.linspace(-0.5, 2.7, 14)
        X_task[start:start + 14, b] = h
    X_const = np.ones((n_vols, 1))
    t = np.linspace(-1, 1, n_vols)
    P = np.polynomial.legendre.legvander(t, 2)[:, 1:]
    motion = rng.normal(0, 0.1, size=(n_vols, 6))
    wm = rng.normal(0, 1, size=(n_vols, 1))
    csf = rng.normal(0, 1, size=(n_vols, 1))
    return np.column_stack([X_task, X_const, P, motion, wm, csf])
