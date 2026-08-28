"""Per-volume and per-block quality control — roadmap B1/B2 (review gates).

Pure-numpy scoring primitives that can gate the loop at two points:
- per volume, before the metric is computed (B1: realignment/quality review gate —
  DVARS-like change and framewise displacement from the motion parameters);
- per block, aggregating the volume flags into an accept/reject verdict (B2:
  block-level metric veto).

Thresholds follow the real-time fMRI QC literature (FD ~ 0.5 mm; Power et al. 2012;
HBM 2020 real-time quality and denoising). These primitives are deliberately
stateless and deterministic; the loop decides how to act on the flags.
"""
import numpy as np


def dvars(vol, prev_vol):
    """DVARS: RMS of the voxel-wise temporal difference (Power et al. 2012)."""
    d = np.asarray(vol, float) - np.asarray(prev_vol, float)
    return float(np.sqrt(np.mean(d ** 2)))


def framewise_displacement(motion_params, radius=50.0):
    """Framewise displacement from rigid motion parameters (3 translations mm,
    3 rotations rad): sum of |Delta translation| + radius * |Delta rotation|.
    Returns the maximum FD over the motion-parameter sequence."""
    mp = np.asarray(motion_params, float)
    if mp.size == 0:
        return 0.0
    if mp.ndim == 1:
        mp = mp.reshape(1, -1)
    d = np.diff(mp, axis=0)
    if len(d) == 0:
        return 0.0
    fd = np.abs(d[:, :3]).sum(1) + radius * np.abs(d[:, 3:6]).sum(1)
    return float(fd.max())


def flag_volume(vol, prev_vol, motion_params=None, fd_threshold=0.5, dvars_threshold=None):
    """Score one volume against the previous one. Returns a dict with `dvars`, `fd`
    (None if no motion parameters given) and `flagged` (bool). Flagged when
    dvars > dvars_threshold (if given) or fd > fd_threshold (if motion given)."""
    out = {
        "dvars": dvars(vol, prev_vol),
        "fd": framewise_displacement(motion_params) if motion_params is not None else None,
    }
    flags = []
    if dvars_threshold is not None:
        flags.append(out["dvars"] > dvars_threshold)
    if motion_params is not None:
        flags.append((out["fd"] or 0.0) > fd_threshold)
    out["flagged"] = bool(flags and any(flags))
    return out


def block_qc(volume_flags, flag_threshold=0.2):
    """Aggregate per-volume flags over one block: fraction of flagged volumes and an
    accept/reject verdict (reject when the flagged fraction exceeds the threshold)."""
    vf = np.asarray(volume_flags, bool)
    frac = float(vf.mean()) if len(vf) else 0.0
    return {
        "n_volumes": int(len(vf)),
        "flagged_fraction": frac,
        "verdict": "reject" if frac > flag_threshold else "accept",
    }
