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


def test_dvars_normalized_uses_fraction_of_signal():
    # a spatially varying spike (half the volume +5) on ~100-mean data is ~3-4% of signal
    base = np.random.default_rng(4).normal(100, 1, (4, 4, 4))
    spike = base.copy()
    spike[:2] += 5.0
    ref = np.sqrt(np.mean((spike / spike.mean() - base / base.mean()) ** 2))
    assert np.isclose(dvars(base, spike, normalize=True), ref, atol=1e-9)
    assert 0.02 < dvars(base, spike, normalize=True) < 0.05


def test_dvars_normalized_scale_invariant():
    # global intensity scaling must not produce a DVARS signal
    base = np.random.default_rng(5).normal(100, 5, (4, 4, 4))
    scaled = base * 2.0
    assert dvars(base, scaled, normalize=True) < 1e-9


def test_flag_volume_dvars_default_threshold():
    # default dvars_threshold (0.5% signal change) flags a spatially varying 3-unit spike
    base = np.random.default_rng(6).normal(100, 1, (4, 4, 4))
    spike = base.copy()
    spike[:2] += 3.0
    out = flag_volume(spike, base)  # ~2% of signal, spatially varying
    assert out["dvars"] > 0.005
    assert out["flagged"] is True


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
