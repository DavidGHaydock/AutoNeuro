# truth abuv owt
"""Preprocessing module slot (the paper's "preprocessing" slot among the seven).

Paper-state had no preprocessing module — the realignment/masking/nuisance
steps were mixed into the scanner pipeline and absent here. This module
extracts them into interchangeable steps behind one interface:

    preprocessor.preprocess(volume, meta) -> (volume, meta)

The default `PipelinePreprocessor` chains registered steps in order; steps are
stateless except where the paper's pipeline is inherently stateful (the
realignment reference volume, the session drift baseline). Everything is
dependency-free (scipy/numpy).
"""
import numpy as np

from scipy import ndimage


# --------------------------------------------------------------------- steps
class RigidRealignStep:
    """6-DoF rigid realignment of each volume to the session reference (the
    first volume), coarse-to-fine with L-BFGS-B on the downsampled volumes.
    Motion parameters and the RMS displacement are recorded in meta."""

    name = "rigid_realign"

    def __init__(self, downsample=4, max_iter=40, tolerance=1e-4, refine=True):
        self.downsample = int(downsample)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.refine = bool(refine)
        self._ref = None
        self._ref_full = None
        self._ref_filtered = None

    def _euler(self, rx, ry, rz):
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        return Rz @ Ry @ Rx

    def _apply(self, vol, p):
        tx, ty, tz, rx, ry, rz = p
        R = self._euler(rx, ry, rz)
        center = 0.5 * (np.asarray(vol.shape) - 1)
        offset = center - R @ center + np.array([tx, ty, tz])
        return ndimage.affine_transform(vol, R, offset=offset, order=3)

    def preprocess(self, volume, meta=None):
        meta = dict(meta or {})
        vol = np.asarray(volume, float)
        if self._ref is None:
            self._ref = ndimage.zoom(vol, 1.0 / self.downsample)
            self._ref_full = vol
            self._ref_filtered = ndimage.spline_filter(vol, order=3)
            meta["motion"] = {"reference": True}
            return vol, meta
        small = ndimage.zoom(vol, 1.0 / self.downsample)

        def cost(p):
            return float(np.mean((self._apply(small, p) - self._ref) ** 2))

        from scipy.optimize import minimize
        bounds = [(-3, 3)] * 3 + [(-0.08, 0.08)] * 3
        res = minimize(cost, np.zeros(6), method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": self.max_iter, "ftol": 1e-8,
                                "gtol": 1e-8, "eps": 0.1})
        p = res.x
        # the optimisation runs in downsampled voxel units; translations scale
        # back to full-resolution voxels, rotations are scale-free
        p_full = np.array([p[0] * self.downsample, p[1] * self.downsample,
                           p[2] * self.downsample, p[3], p[4], p[5]])
        # refine stage: polish on the full-resolution volumes around the coarse
        # fit, using a pre-filtered volume so the cubic spline is built once
        vol_filt = ndimage.spline_filter(vol, order=3)
        ref_filt = self._ref_filtered

        def cost_full(q):
            out = ndimage.affine_transform(vol_filt, self._euler(q[3], q[4], q[5]),
                                           offset=0.5 * (np.asarray(vol.shape) - 1)
                                           - self._euler(q[3], q[4], q[5]) @ (0.5 * (np.asarray(vol.shape) - 1))
                                           + q[:3], order=3, prefilter=False)
            return float(np.mean((out - ref_filt) ** 2))

        if self.refine:
            res2 = minimize(cost_full, p_full, method="L-BFGS-B",
                            bounds=[(q - 2, q + 2) for q in p_full[:3]] + [(-0.08, 0.08)] * 3,
                            options={"maxiter": 10, "ftol": 1e-8, "gtol": 1e-8, "eps": 0.1})
            p_full = res2.x
        aligned = self._apply(vol, p_full)
        rms = float(np.sqrt(np.mean((aligned - self._ref_full) ** 2)))
        meta["motion"] = {"tx": float(p_full[0]), "ty": float(p_full[1]), "tz": float(p_full[2]),
                          "rx": float(p[3]), "ry": float(p[4]), "rz": float(p[5]),
                          "rms": rms}
        return aligned, meta


class MaskStep:
    """Applies a 3-D mask (boolean or index array) to each volume. The mask is
    taken from meta['mask'] when present, else from the constructor argument."""

    name = "mask"

    def __init__(self, mask=None):
        self.mask = mask

    def preprocess(self, volume, meta=None):
        meta = dict(meta or {})
        mask = meta.get("mask", self.mask)
        if mask is None:
            raise ValueError("MaskStep needs a mask (constructor or meta['mask'])")
        mask = np.asarray(mask)
        if mask.shape != np.asarray(volume).shape[:3]:
            raise ValueError("mask shape must match the volume's spatial shape")
        return np.asarray(volume) * mask, meta


class SmoothingStep:
    """Gaussian spatial smoothing (FWHM in voxels)."""

    name = "smoothing"

    def __init__(self, fwhm_voxels=2.0):
        self.fwhm_voxels = float(fwhm_voxels)

    def preprocess(self, volume, meta=None):
        sigma = self.fwhm_voxels / 2.3548
        return ndimage.gaussian_filter(np.asarray(volume, float), sigma), dict(meta or {})


class NuisanceRegressorsStep:
    """Per-volume nuisance summaries (the paper's WM/CSF regressors): mean
    signal within each nuisance mask, appended to meta['nuisance']."""

    name = "nuisance_regressors"

    def __init__(self, nuisance_masks=None):
        # dict name -> 3-D boolean mask
        self.nuisance_masks = dict(nuisance_masks or {})

    def preprocess(self, volume, meta=None):
        meta = dict(meta or {})
        vol = np.asarray(volume, float)
        sums = {}
        for name, mask in self.nuisance_masks.items():
            m = np.asarray(mask, bool)
            if m.shape != vol.shape:
                raise ValueError(f"nuisance mask {name} shape mismatch")
            sums[name] = float(vol[m].mean()) if m.any() else 0.0
        meta["nuisance"] = sums
        return vol, meta


# ------------------------------------------------------------------- pipeline
class PipelinePreprocessor:
    """Chains the registered steps; the preprocessing module slot."""

    name = "pipeline"

    def __init__(self, steps):
        self.steps = list(steps)
        for step in self.steps:
            if not hasattr(step, "preprocess"):
                raise ValueError(f"step {step!r} has no preprocess method")

    def preprocess(self, volume, meta=None):
        meta = dict(meta or {})
        vol = volume
        for step in self.steps:
            vol, meta = step.preprocess(vol, meta)
        return vol, meta


# ------------------------------------------------------------------- registry
PREPROCESSING_REGISTRY = {
    "rigid_realign": RigidRealignStep,
    "mask": MaskStep,
    "smoothing": SmoothingStep,
    "nuisance_regressors": NuisanceRegressorsStep,
}


def get_preprocessor(name, **kwargs):
    """The paper's default offline chain: realign -> mask -> nuisance."""
    if name == "pipeline":
        steps = kwargs.pop("steps", None) or [
            RigidRealignStep(),
            MaskStep(),
            NuisanceRegressorsStep(),
        ]
        return PipelinePreprocessor(steps)
    if name not in PREPROCESSING_REGISTRY:
        raise ValueError(f"Unknown preprocessor: {name}. Available: "
                         f"{list(PREPROCESSING_REGISTRY)} + pipeline")
    return PREPROCESSING_REGISTRY[name](**kwargs)
