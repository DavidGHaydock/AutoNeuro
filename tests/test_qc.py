"""Tests for the per-volume / per-block QC primitives — roadmap B1/B2."""
import numpy as np

from autoNeuro.processing.qc import dvars, framewise_displacement, flag_volume, block_qc


def test_dvars_zero_for_identical_volumes():
    vol = np.random.default_rng(0).normal(0, 1, (4, 4, 4))
    assert dvars(vol, vol) == 0.0


def test_dvars_spike_detected():
    base = np.random.default_rng(1).normal(0, 1, (4, 4, 4))
    spike = base + 5.0
    assert dvars(base, spike) == 5.0


def test_framewise_displacement_known_motion():
    # 1 mm translation step -> FD = 1.0; rotation ignored for pure translation
    motion = np.array([[0.0, 0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0, 0]])
    assert framewise_displacement(motion) == 1.0


def test_framewise_displacement_rotation_scaled_by_radius():
    motion = np.array([[0.0, 0, 0, 0, 0, 0], [0, 0, 0, 0.1, 0, 0]])
    assert np.isclose(framewise_displacement(motion, radius=50.0), 5.0)


def test_flag_volume_thresholds():
    base = np.random.default_rng(2).normal(0, 1, (4, 4, 4))
    noisy = base + 3.0
    out = flag_volume(noisy, base, dvars_threshold=1.0)
    assert out["flagged"] is True
    out2 = flag_volume(base, base.copy(), dvars_threshold=1.0)
    assert out2["flagged"] is False


def test_flag_volume_motion_flag():
    base = np.random.default_rng(3).normal(0, 1, (4, 4, 4))
    motion = np.array([[0.0] * 6, [2.0, 0, 0, 0, 0, 0]])
    out = flag_volume(base, base.copy(), motion_params=motion, fd_threshold=0.5)
    assert out["fd"] == 2.0
    assert out["flagged"] is True


def test_block_qc_verdict():
    assert block_qc([False] * 10, flag_threshold=0.2)["verdict"] == "accept"
    assert block_qc([True] * 3 + [False] * 7, flag_threshold=0.2)["verdict"] == "reject"
    assert block_qc([], flag_threshold=0.2)["verdict"] == "accept"
