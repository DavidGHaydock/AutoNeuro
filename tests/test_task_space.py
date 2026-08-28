import numpy as np
from autoNeuro.core.task_space import TaskSpace, DiscreteTaskSpace, ContinuousTaskSpace, EmbeddedTaskSpace


def test_task_space_basics():
    ts = TaskSpace([-1.0, 0.0, 1.0], task_ids=["a", "b", "c"])
    assert len(ts) == 3
    assert ts.points.shape == (3, 1)
    assert ts.coord_of([0.0]) == "b"
    assert np.allclose(ts.to_coord("c"), [1.0])
    K = ts.kernel(ts.points)
    assert K.shape == (3, 3) and np.allclose(np.diag(K), 1.0)


def test_continuous():
    ts = ContinuousTaskSpace(bounds=[[-1, 1], [-1, 1]], n_grid_per_dim=11)
    assert len(ts) == 121
    assert ts.sample(5).shape == (5, 2)


def test_embedded():
    rng = np.random.default_rng(0)
    feats = rng.standard_normal((8, 12))
    ts = EmbeddedTaskSpace(feats, n_components=2, method="pca")
    assert ts.points.shape == (8, 2)
    assert ts.dimensions == ["latent_1", "latent_2"]
