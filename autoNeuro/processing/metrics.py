"""Metrics the agent can optimise. Each returns one value per completed block.

Add one with @register_metric. MetricsCalculator is what the scanner loop calls.
"""
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, List

import numpy as np
from scipy.stats import norm, t as t_dist

from core.config import config
from utils.error_handling import ErrorHandler
from utils.logging_utils import setup_logging_for_component


METRICS: dict[str, type["Metric"]] = {}


class Metric(ABC):
    name: ClassVar[str] = ""
    summary: ClassVar[str] = ""
    param_choices: ClassVar[dict] = {}
    requires_regions: ClassVar[tuple] = (1, None)
    accepts_voxels: ClassVar[bool] = False

    def __init__(self, **params):
        self.params = dict(params)
        self._uncertainty: np.ndarray | None = None

    @abstractmethod
    def compute(self, data: np.ndarray, design_matrix: np.ndarray, n_blocks: int, save_path=None, block_ids=None) -> np.ndarray: ...

    def uncertainty(self) -> np.ndarray | None:
        return self._uncertainty


def register_metric(cls: type[Metric]) -> type[Metric]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} needs a class attribute `name`")
    if cls.name in METRICS:
        raise ValueError(f"metric name '{cls.name}' already registered by {METRICS[cls.name].__name__}")
    METRICS[cls.name] = cls
    return cls


def make_metric(name: str, **params) -> Metric:
    try:
        cls = METRICS[name]
    except KeyError:
        raise KeyError(f"unknown metric '{name}'; available: {sorted(METRICS)}") from None
    return cls(**params)


def available_metrics() -> list[str]:
    return sorted(METRICS)


def resolve_region_names(params: dict, names) -> dict:
    if not names:
        return dict(params)
    lookup = {n: i for i, n in enumerate(names)}
    conv = lambda v: lookup[v] if isinstance(v, str) and v in lookup else v
    out = {}
    for k, v in params.items():
        if k == "weights" and isinstance(v, dict):
            out[k] = {conv(a): b for a, b in v.items()}
        elif k == "regions" and isinstance(v, (list, tuple)):
            out[k] = [conv(a) for a in v]
        elif k == "region":
            out[k] = conv(v)
        else:
            out[k] = v
    return out


def _save(step_name, block_id, payload, save_path):
    if save_path is None:
        return
    from utils.saving_utils import save_glm_step
    save_glm_step(step_name, block_id, payload, save_path)


PREWHITEN_MODES = ("none", "ar1")
SCALES = ("z", "beta")


def _fit_ols(X, y):
    betas, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ betas
    df = len(y) - X.shape[1]
    sigma2 = float(np.sum(resid ** 2) / df)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    return betas, resid, df, sigma2, cov


def _ar1_rho(resid):
    """Lag-1 autocorrelation of a residual series (the AR(1) coefficient estimate)."""
    r0, r1 = resid[:-1], resid[1:]
    denom = float(np.sum(r0 * r0))
    return float(np.sum(r0 * r1) / denom) if denom > 0 else 0.0


def glm_fit(X, y, prewhiten="ar1"):
    """Fit one region's time series to the design. AR(1) prewhitening is the
    toolbox default (Architecture, Brain Metric: OLS with default AR(1)
    prewhitening of the residual time series)."""
    if prewhiten not in PREWHITEN_MODES:
        raise ValueError(f"prewhiten must be one of {PREWHITEN_MODES}, not {prewhiten!r}")
    betas, resid, df, sigma2, cov = _fit_ols(X, y)
    rho = 0.0
    if prewhiten == "ar1":
        rho = _ar1_rho(resid)
        rho = float(np.clip(rho, -0.99, 0.99))
        w = np.sqrt(1.0 - rho ** 2)
        Xw = np.vstack([X[:1] * w, X[1:] - rho * X[:-1]])
        yw = np.concatenate([y[:1] * w, y[1:] - rho * y[:-1]])
        betas, resid, df, sigma2, cov = _fit_ols(Xw, yw)
    return {"betas": betas, "resid": resid, "df": df, "sigma2": sigma2, "cov": cov, "rho": rho}


def _parse_weights(weights):
    """{region index: weight}; keys may arrive as strings from YAML or the console."""
    if not weights:
        raise ValueError("weights must map region index to weight, e.g. {0: 1, 1: -1}")
    out = {}
    for k, v in dict(weights).items():
        out[int(k)] = float(v)
    return out


def _block_windows(block_ids, n_blocks, lag_volumes=0):
    """Row indices of each task block 1..n_blocks, shifted by lag_volumes (to skip the haemodynamic rise)."""
    if block_ids is None:
        raise ValueError("this metric needs block_ids (which block each volume belongs to); the scanner loop passes them")
    ids = np.asarray(block_ids).reshape(-1)
    windows = []
    for b in range(1, n_blocks + 1):
        idx = np.where(ids == b)[0]
        if lag_volumes and len(idx):
            idx = np.arange(idx[0] + lag_volumes, idx[-1] + 1 + lag_volumes)
            idx = idx[idx < len(ids)]
        windows.append(idx)
    return windows


@register_metric
class RegionContrast(Metric):
    name = "region_contrast"
    summary = "weighted contrast of regions' GLM z (or beta); any number of regions"
    requires_regions = (1, None)
    param_choices = {"scale": SCALES, "prewhiten": PREWHITEN_MODES}

    def __init__(self, weights=None, scale="z", prewhiten="ar1"):
        super().__init__(weights=weights, scale=scale, prewhiten=prewhiten)
        self.weights = _parse_weights(weights if weights is not None else {0: 1, 1: -1})
        if scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}, not {scale!r}")
        self.scale, self.prewhiten = scale, prewhiten
        if prewhiten not in PREWHITEN_MODES:
            raise ValueError(f"prewhiten must be one of {PREWHITEN_MODES}, not {prewhiten!r}")

    def compute(self, data, design_matrix, n_blocks, save_path=None, block_ids=None) -> np.ndarray:
        data = np.asarray(data, float)
        X = np.asarray(design_matrix, float)
        regions = list(self.weights)
        if max(regions) >= data.shape[1]:
            raise ValueError(f"weights name region {max(regions)} but the data has {data.shape[1]} regions")
        fits = {j: glm_fit(X, data[:, j], self.prewhiten) for j in regions}
        tag = lambda j: ("a", "b")[regions.index(j)] if regions == [0, 1] else str(j)
        _save("betas", n_blocks, {f"betas_{tag(j)}": fits[j]["betas"].tolist() for j in regions}, save_path)
        _save("residuals", n_blocks, {f"residuals_{tag(j)}": fits[j]["resid"].tolist() for j in regions}, save_path)
        _save("sigma2", n_blocks, {f"sigma2_{tag(j)}": fits[j]["sigma2"] for j in regions}, save_path)
        _save("cov", n_blocks, {f"cov_{tag(j)}": fits[j]["cov"].tolist() for j in regions}, save_path)
        if self.prewhiten != "none":
            _save("rho", n_blocks, {f"rho_{tag(j)}": fits[j]["rho"] for j in regions}, save_path)

        metrics = np.zeros(n_blocks)
        unc = np.zeros(n_blocks)
        t_values, z_values = [], []
        for i in range(n_blocks):
            t_row, z_row = [], []
            for j in regions:
                f = fits[j]
                t = f["betas"][i] / np.sqrt(f["cov"][i, i])
                z = norm.ppf(t_dist.cdf(t, df=f["df"]))
                t_row.append(float(t)); z_row.append(float(z))
            t_values.append(t_row); z_values.append(z_row)
            if self.scale == "z":
                metrics[i] = sum(self.weights[j] * z_row[k] for k, j in enumerate(regions))
                unc[i] = np.sqrt(sum(w * w for w in self.weights.values()))
            else:
                metrics[i] = sum(self.weights[j] * fits[j]["betas"][i] for j in regions)
                unc[i] = np.sqrt(sum(self.weights[j] ** 2 * fits[j]["cov"][i, i] for j in regions))
        _save("t_values", n_blocks, t_values, save_path)
        _save("z_values", n_blocks, z_values, save_path)
        self._uncertainty = unc
        return metrics


@register_metric
class TwoRegionGLMDiff(RegionContrast):
    """z(region a) - z(region b), the paper's metric."""
    name = "two_regions_glm_diff"
    summary = "z(region a) − z(region b) from a GLM over the run"
    requires_regions = (2, None)
    param_choices = {"scale": SCALES, "prewhiten": PREWHITEN_MODES}

    def __init__(self, scale="z", prewhiten="ar1"):
        super().__init__(weights={0: 1, 1: -1}, scale=scale, prewhiten=prewhiten)
        self.params = {"scale": scale, "prewhiten": prewhiten}


@register_metric
class PercentSignalChange(Metric):
    """Block mean of one region as % of the run mean."""
    name = "percent_signal_change"
    summary = "mean signal of one region in the block, % of the run mean"
    requires_regions = (1, None)

    def __init__(self, region=0, lag_volumes=0):
        super().__init__(region=region, lag_volumes=lag_volumes)
        self.region, self.lag = int(region), int(lag_volumes)

    def compute(self, data, design_matrix, n_blocks, save_path=None, block_ids=None) -> np.ndarray:
        y = np.asarray(data, float)[:, self.region]
        base = float(np.mean(y)) or 1.0
        out = np.zeros(n_blocks)
        for i, idx in enumerate(_block_windows(block_ids, n_blocks, self.lag)):
            out[i] = 100.0 * (float(np.mean(y[idx])) - base) / base if len(idx) else 0.0
        self._uncertainty = None
        return out


@register_metric
class PairCorrelation(Metric):
    """Within-block correlation of two regions (Fisher z)."""
    name = "pair_correlation"
    summary = "within-block correlation of two regions (Fisher z)"
    requires_regions = (2, None)

    def __init__(self, regions=(0, 1), lag_volumes=0):
        super().__init__(regions=list(regions), lag_volumes=lag_volumes)
        self.regions = [int(r) for r in regions]
        if len(self.regions) != 2:
            raise ValueError("pair_correlation needs exactly two regions")
        self.lag = int(lag_volumes)

    def compute(self, data, design_matrix, n_blocks, save_path=None, block_ids=None) -> np.ndarray:
        d = np.asarray(data, float)
        out, unc = np.zeros(n_blocks), np.full(n_blocks, np.inf)
        for i, idx in enumerate(_block_windows(block_ids, n_blocks, self.lag)):
            if len(idx) < 4:
                continue
            x, y = d[idx, self.regions[0]], d[idx, self.regions[1]]
            if x.std() == 0 or y.std() == 0:
                continue
            r = float(np.clip(np.corrcoef(x, y)[0, 1], -0.999999, 0.999999))
            out[i] = np.arctanh(r)
            unc[i] = 1.0 / np.sqrt(len(idx) - 3)
        self._uncertainty = unc
        return out


def von_neumann_entropy(eigenvalues) -> float:
    """Von Neumann entropy from the eigenvalues of one window (DySCo)."""
    lam = np.asarray(eigenvalues, float)
    lam = lam[lam > 0]
    if lam.size == 0:
        return 0.0
    p = lam / lam.sum()
    return float(-np.sum(p * np.log(p)))


@register_metric
class DyscoEntropy(Metric):
    """DySCo entropy of the block."""
    name = "dysco_entropy"
    summary = "DySCo entropy of the regions' correlation matrix within the block"
    requires_regions = (3, None)
    accepts_voxels = True

    def __init__(self, regions=None, n_eigen=None, lag_volumes=0):
        super().__init__(regions=regions, n_eigen=n_eigen, lag_volumes=lag_volumes)
        self.regions = None if regions is None else [int(r) for r in regions]
        self.n_eigen = None if n_eigen is None else int(n_eigen)
        self.lag = int(lag_volumes)

    @staticmethod
    def window_eigenvalues(window: np.ndarray, n_eigen=None) -> np.ndarray:
        T, N = window.shape
        sd = window.std(axis=0, ddof=1)
        sd[sd == 0] = 1.0
        Z = (window - window.mean(axis=0)) / sd / np.sqrt(T - 1)
        mini = Z @ Z.T
        lam = np.sort(np.linalg.eigvalsh(mini))[::-1]
        k = min(T - 1, N) if n_eigen is None else min(n_eigen, T, N)
        return np.clip(lam[:k], 0.0, None)

    def compute(self, data, design_matrix, n_blocks, save_path=None, block_ids=None) -> np.ndarray:
        d = np.asarray(data, float)
        cols = list(range(d.shape[1])) if self.regions is None else self.regions
        if len(cols) < 2:
            raise ValueError("dysco_entropy needs at least two regions")
        out = np.zeros(n_blocks)
        for i, idx in enumerate(_block_windows(block_ids, n_blocks, self.lag)):
            if len(idx) < 3:
                continue
            out[i] = von_neumann_entropy(self.window_eigenvalues(d[idx][:, cols], self.n_eigen))
        self._uncertainty = None
        return out


_RESPONSES = None


def _set_responses(r):
    global _RESPONSES
    _RESPONSES = r


BEHAVIOUR_MEASURES = ("accuracy", "hit_rate", "d_prime", "speed", "rate", "rate_match")


@register_metric
class Behaviour(Metric):
    name = "behaviour"
    summary = "the participant's performance per block from button presses: accuracy, hit rate, d', speed, or tapping rate"
    param_choices = {"measure": BEHAVIOUR_MEASURES}
    requires_regions = (0, None)
    accepts_voxels = True

    def __init__(self, measure="accuracy", fill=0.0):
        if measure not in BEHAVIOUR_MEASURES:
            raise ValueError(f"measure must be one of {BEHAVIOUR_MEASURES}, not {measure!r}")
        super().__init__(measure=measure, fill=fill)
        self.measure, self.fill = measure, float(fill)

    def compute(self, data, design_matrix, n_blocks, save_path=None, block_ids=None, responses=None) -> np.ndarray:
        r = responses if responses is not None else _RESPONSES
        if r is None:
            return np.full(n_blocks, self.fill)
        v = r.per_block(n_blocks, self.measure)
        return np.where(np.isnan(v), self.fill, v)


@register_metric
class WeightedSum(Metric):
    """Scalarised multi-metric: sum of weight * metric over named parts."""
    name = "weighted_sum"
    summary = "weighted sum of named metrics"
    requires_regions = (0, None)
    accepts_voxels = True

    def __init__(self, parts: list[dict] | None = None):
        super().__init__(parts=parts)
        if not parts:
            raise ValueError("weighted_sum needs a non-empty 'parts' list of {name, weight[, params]}")
        self.parts = [(make_metric(p["name"], **p.get("params", {})), float(p.get("weight", 1.0))) for p in parts]

    def compute(self, data, design_matrix, n_blocks, save_path=None, block_ids=None) -> np.ndarray:
        total = np.zeros(n_blocks)
        var = np.zeros(n_blocks)
        all_have_uncertainty = True
        for i, (metric, w) in enumerate(self.parts):
            total += w * metric.compute(data, design_matrix, n_blocks, save_path if i == 0 else None, block_ids=block_ids)
            u = metric.uncertainty()
            if u is None:
                all_have_uncertainty = False
            else:
                var += (w * np.asarray(u, float)) ** 2
        self._uncertainty = np.sqrt(var) if all_have_uncertainty else None
        return total


class MetricsCalculator:
    """
    MetricsCalculator requires a logger or experiment_manager for logging. No fallback logger creation is allowed.
    """
    def __init__(self):
        self.config = config

        self.logger = setup_logging_for_component("MetricsCalculator", add_console_handler=True)

        self.error_handler = ErrorHandler(self.logger)
        self.metric_history: List[float] = []
        self.threshold_history: List[float] = []
        self.last_uncertainty = None
        self.last_logged: dict = {}

    def region_names(self):
        from core.config import region_names_for
        import os
        mask = getattr(self.config, "mask_file", None)
        if not mask:
            return None
        if str(mask).lower() == "none":
            return region_names_for(None)
        path = mask if os.path.isabs(mask) else os.path.join(self.config.base_dir, "Data", "mask", mask)
        return region_names_for(path)

    def compute_target_metric(self, data, design_matrix, n_blocks, save_path, block_ids=None, responses=None) -> np.ndarray:
        _set_responses(responses)

        metric_func_name = self.config.target_metric
        try:
            start_time = time.time()

            metric_obj = make_metric(metric_func_name, **resolve_region_names(getattr(self.config, "metric_params", {}), self.region_names()))
            metric = metric_obj.compute(data, design_matrix, n_blocks, save_path, block_ids=block_ids)
            self.last_uncertainty = metric_obj.uncertainty()

            self.last_logged = {}
            for name in self.config.logged_metrics:
                self.last_logged[name] = np.asarray(make_metric(name).compute(data, design_matrix, n_blocks, None, block_ids=block_ids)).tolist()
            if self.last_logged and save_path:
                folder = Path(save_path) / "logged_metrics"
                folder.mkdir(parents=True, exist_ok=True)
                with open(folder / f"logged_block{n_blocks}.json", "w") as f:
                    json.dump(self.last_logged, f)

            duration = time.time() - start_time  # ⏱️ END BENCHMARK

            # Store metric in history
            self.metric_history.append(metric)

            if self.logger:
                metric_str = ", ".join(f"{m:.4f}" for m in metric)  # for arrays
                self.logger.info(
                    f"📊 Metric '{metric_func_name}' computed in {duration:.3f}s | value={metric_str}"
                )

            return metric

        except Exception as e:
            self.error_handler.handle_error(e, f"target metric computation ({metric_func_name})")
            raise

    # ----------------------------------------------------
    # Utils
    # ----------------------------------------------------

    def get_metric_statistics(self) -> dict:
        """Get statistics about computed metrics."""
        try:
            if not self.metric_history:
                return {}

            stats = {
                'mean': np.mean(self.metric_history),
                'std': np.std(self.metric_history),
                'min': np.min(self.metric_history),
                'max': np.max(self.metric_history),
                'count': len(self.metric_history)
            }

            if self.threshold_history:
                stats['avg_threshold'] = np.mean(self.threshold_history)
                stats['current_threshold'] = self.threshold_history[-1]

            return stats

        except Exception as e:
            self.error_handler.handle_error(e, "metric statistics calculation")
            return {}


@register_metric
class TwoRegionsGLMKalman(Metric):
    """The paper's sequential estimator (Roche-style): a state-augmented
    AR(1)-noise Kalman filter for the block-level two-region contrast, with
    rho and the innovation variance estimated from the OLS residuals of the
    history in hand. z-scores come from the Gaussian posterior, deflating the
    OLS variance inflation under autocorrelated noise."""

    name = "two_regions_glm_kalman"
    summary = "Two-region contrast via a sequential AR(1)-noise Kalman GLM."
    param_choices = {"region_order": ["cminusf", "fminusc"]}
    requires_regions = (2, None)

    def __init__(self, region_order="cminusf", rho_bounds=(-0.99, 0.99), **params):
        super().__init__(region_order=region_order, **params)
        self.region_order = region_order
        self.rho_bounds = tuple(rho_bounds)

    def compute(self, data, design_matrix, n_blocks, save_path=None, block_ids=None):
        import warnings
        import numpy as np
        X = np.asarray(design_matrix, float)
        data = np.asarray(data, float)
        if data.shape[1] < 2:
            raise ValueError("requires >= 2 regions")
        ra, rb = ((data[:, 0], data[:, 1]) if self.region_order == "cminusf"
                  else (data[:, 1], data[:, 0]))
        metrics = np.zeros(n_blocks)
        for region, sign in ((ra, -1.0), (rb, 1.0)):
            betas, *_ = np.linalg.lstsq(X, region, rcond=None)
            resid = region - X @ betas
            rho = self._ar1_rho(resid)
            eta = resid[1:] - rho * resid[:-1]
            s2 = max(float(np.var(eta, ddof=1)) if len(eta) > 2 else 1.0, 1e-9)
            p = X.shape[1]
            F = np.zeros((p + 1, p + 1)); F[:p, :p] = np.eye(p); F[p, p] = rho
            Q = np.zeros((p + 1, p + 1)); Q[p, p] = s2
            s = np.zeros(p + 1); s[:p] = betas; s[p] = resid[0] if len(resid) else 0.0
            P = np.eye(p + 1)
            for t in range(len(region)):
                H = np.zeros(p + 1); H[:p] = X[t]; H[p] = 1.0
                sp = F @ s
                Pp = F @ P @ F.T + Q
                zt = region[t] - H @ sp
                S = float(H @ Pp @ H + 1e-10)
                K = Pp @ H / S
                s = sp + K * zt
                P = (np.eye(p + 1) - np.outer(K, H)) @ Pp
            se = np.sqrt(np.clip(np.diag(P)[:n_blocks], 1e-12, None))
            metrics += sign * (s[:n_blocks] / se)
        return metrics

    def _ar1_rho(self, resid):
        if len(resid) < 4:
            return 0.0
        r = resid - resid.mean()
        denom = float(np.dot(r[:-1], r[:-1]))
        if denom < 1e-12:
            return 0.0
        return float(np.clip(np.dot(r[:-1], r[1:]) / denom, *self.rho_bounds))
