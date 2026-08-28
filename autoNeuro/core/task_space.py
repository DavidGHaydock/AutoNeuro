"""TaskSpace abstraction (P0; mirrors autoNeuro/core/task_space.py)."""
import json
import numpy as np


class TaskSpace:
    def __init__(self, points, task_ids=None, dimensions=None):
        self.points = np.asarray(points, float)
        if self.points.ndim == 1:
            self.points = self.points.reshape(-1, 1)
        self.task_ids = list(task_ids) if task_ids is not None else [f"task_{i}" for i in range(len(self.points))]
        self.dimensions = dimensions if dimensions is not None else [f"dimension_{i+1}" for i in range(self.points.shape[1])]

    def __len__(self):
        return len(self.points)

    def kernel(self, x, y=None):
        if y is None:
            y = self.points
        d2 = np.sum((np.asarray(x)[:, None, :] - np.asarray(y)[None, :, :]) ** 2, axis=-1)
        return np.exp(-d2 / 2.0)

    def to_coord(self, task_id):
        return self.points[self.task_ids.index(task_id)]

    def coord_of(self, point):
        return self.task_ids[int(np.argmin(np.sum((self.points - np.asarray(point)) ** 2, axis=-1)))]


class DiscreteTaskSpace(TaskSpace):
    def __init__(self, summary_path=None, index_path=None, points=None, task_ids=None):
        if points is not None:
            super().__init__(points, task_ids=task_ids)
            return
        with open(summary_path) as f:
            summary = json.load(f)
        dims = summary["dimensions"]
        pts, ids = [], []
        for t in summary["tasks"]:
            pts.append([t["dimension_values"][d] for d in dims])
            ids.append(t.get("task_id") or t.get("variant_id"))
        super().__init__(pts, task_ids=ids, dimensions=dims)


class ContinuousTaskSpace(TaskSpace):
    def __init__(self, bounds, n_grid_per_dim=11):
        self.bounds = np.asarray(bounds, float)
        self.n_grid_per_dim = n_grid_per_dim
        axes = [np.linspace(b[0], b[1], n_grid_per_dim) for b in self.bounds]
        mesh = np.meshgrid(*axes, indexing="ij")
        pts = np.column_stack([m.ravel() for m in mesh])
        super().__init__(pts, dimensions=[f"dimension_{i+1}" for i in range(len(bounds))])

    def sample(self, n=1000, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return rng.uniform(lo, hi, size=(n, len(lo)))


class EmbeddedTaskSpace(TaskSpace):
    """Low-dim embedding of high-dim task features . method: pca | mds | umap."""
    def __init__(self, features, n_components=2, method="pca", seed=0, scale=True):
        from sklearn.decomposition import PCA
        from sklearn.manifold import MDS
        self.features = np.asarray(features, float)
        if scale:
            self.features = (self.features - self.features.mean(0)) / (self.features.std(0) + 1e-12)
        if method == "pca":
            emb = PCA(n_components=n_components, random_state=seed).fit_transform(self.features)
        elif method == "mds":
            emb = MDS(n_components=n_components, random_state=seed, normalized_stress="auto").fit_transform(self.features)
        else:
            raise ValueError(method)
        super().__init__(emb, dimensions=[f"latent_{i+1}" for i in range(n_components)])
        self.method = method
