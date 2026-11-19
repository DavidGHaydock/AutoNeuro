# truth abuv owt
"""Tests for the interchangeable preprocessing module."""
import numpy as np
import pytest

from autoNeuro.processing.preprocessing import (
    RigidRealignStep, MaskStep, SmoothingStep, NuisanceRegressorsStep,
    PipelinePreprocessor, get_preprocessor, PREPROCESSING_REGISTRY)


def _phantom(shape=(20, 20, 16)):
    """Two offset gaussian blobs: enough structure to identify all six DoF."""
    z, y, x = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    core = np.exp(-(((x - 10) / 3) ** 2 + ((y - 10) / 3.5) ** 2 + ((z - 8) / 3) ** 2))
    sat = 0.8 * np.exp(-(((x - 13) / 2) ** 2 + ((y - 5) / 2.5) ** 2 + ((z - 12) / 2) ** 2))
    return (core + sat).astype(float)


def _shifted(vol, shift=(1.5, -1.0, 0.5)):
    from scipy import ndimage
    return ndimage.shift(vol, shift, order=1)


def test_realign_recovers_translation():
    ref = _phantom()
    moved = _shifted(ref, (1.5, -1.0, 0.5))
    step = RigidRealignStep(downsample=2)
    out0, meta0 = step.preprocess(ref)
    assert meta0["motion"] == {"reference": True}
    aligned, meta = step.preprocess(moved)
    assert abs(meta["motion"]["tx"] - 1.5) < 0.5
    assert abs(meta["motion"]["ty"] - (-1.0)) < 0.5
    assert abs(meta["motion"]["tz"] - 0.5) < 0.5
    # alignment quality: the RMS mismatch drops by an order of magnitude
    rms_before = np.sqrt(np.mean((moved - ref) ** 2))
    assert meta["motion"]["rms"] < rms_before / 3


def test_mask_applies_and_validates():
    mask = np.zeros((10, 10, 8), bool)
    mask[3:7, 3:7, 3:5] = True
    vol = np.ones((10, 10, 8))
    out, _ = MaskStep(mask).preprocess(vol)
    assert out.sum() == mask.sum()
    with pytest.raises(ValueError):
        MaskStep().preprocess(vol)                 # no mask anywhere
    with pytest.raises(ValueError):
        MaskStep(np.zeros((5, 5, 5), bool)).preprocess(vol)  # shape mismatch


def test_smoothing_reduces_variance():
    rng = np.random.default_rng(0)
    vol = rng.normal(0, 1, (16, 16, 12))
    out, _ = SmoothingStep(fwhm_voxels=4.0).preprocess(vol)
    assert out.std() < vol.std()


def test_nuisance_regressors():
    vol = np.ones((8, 8, 6))
    vol[:4] = 5.0
    wm = np.zeros((8, 8, 6), bool)
    wm[:4] = True
    csf = np.zeros((8, 8, 6), bool)
    csf[6:] = True
    step = NuisanceRegressorsStep({"wm": wm, "csf": csf})
    out, meta = step.preprocess(vol)
    assert meta["nuisance"] == {"wm": 5.0, "csf": 1.0}


def test_pipeline_chains_steps_and_meta_flows():
    ref = _phantom()
    step = PipelinePreprocessor([RigidRealignStep(downsample=2), SmoothingStep(1.5)])
    out0, meta0 = step.preprocess(ref)
    out1, meta1 = step.preprocess(_shifted(ref))
    assert meta0["motion"]["reference"] is True
    assert "motion" in meta1 and meta1["motion"]["rms"] < np.sqrt(np.mean((_shifted(ref) - ref) ** 2))


def test_registry_and_validation():
    assert set(PREPROCESSING_REGISTRY) == {"rigid_realign", "mask", "smoothing", "nuisance_regressors"}
    assert get_preprocessor("pipeline").name == "pipeline"
    assert get_preprocessor("smoothing", fwhm_voxels=3.0).fwhm_voxels == 3.0
    with pytest.raises(ValueError):
        get_preprocessor("no_such_preprocessor")
    with pytest.raises(ValueError):
        PipelinePreprocessor([object()])


def test_config_round_trips_to_preprocessor():
    from autoNeuro.core.config import Config
    from autoNeuro.processing import get_preprocessor
    cfg = Config()
    pre = get_preprocessor(cfg.preprocessing, **cfg.preprocessing_kwargs)
    assert pre.name == "pipeline"
    assert len(pre.steps) == 3
