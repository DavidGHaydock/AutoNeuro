"""LEGACY reference - the original online search module's GP-UCB math, verbatim (for the conformance test).
Reproduces the as-run kernel (free amplitude) + log-decay kappa + UCB argmax (validated against the online runs)."""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel


def legacy_kernel(nu=2.0, len_bounds=(0.1, 1.0), noise_init=0.1):
    return WhiteKernel(noise_level=noise_init) + ConstantKernel(1.0) *         Matern(length_scale=1.0, length_scale_bounds=len_bounds, nu=nu)


def legacy_select(X, y, grid, kappa0=50.0):
    """Original select_next_task: normalise y, fit GP (as-run kernel), UCB argmax with log decay."""
    X = np.asarray(X, float).reshape(-1, 1) if np.asarray(X).ndim == 1 else np.asarray(X, float)
    y = np.asarray(y, float)
    std = np.std(y)
    y_norm = y - np.mean(y) if std == 0 else (y - np.mean(y)) / std
    gpr = GaussianProcessRegressor(kernel=legacy_kernel(), random_state=0, normalize_y=False)
    gpr.fit(X, y_norm)
    mu, sd = gpr.predict(np.asarray(grid, float).reshape(-1, 1), return_std=True)
    kappa = kappa0 / np.log(len(y) + 1)
    acq = mu + kappa * sd
    return grid[np.argmax(acq)], acq
