"""Per-volume and per-block quality control — roadmap B1/B2 (review gates).

Pure-numpy scoring primitives that can gate the loop at two points:
- per volume, before the metric is computed (B1: realignment/quality review gate —
  DVARS-like change and framewise displacement from the motion parameters);
- per block, aggregating the volume flags into an accept/reject verdict (B2:
  block-level metric veto).

Thresholds follow the real-time fMRI QC literature (FD ~ 0.5 mm; Power et al. 2012;
HBM 2020 real-time quality and denoising). DVARS is computed on intensity-normalized
data (each volume scaled by its own mean, fraction-of-signal units), following Power
et al. 2012; the default DVARS flag threshold is 0.5% signal change. These primitives
are deliberately stateless and deterministic; the loop decides how to act on the flags.
"""
import numpy as np


def dvars(vol, prev_vol, normalize=False, eps=1e-9):
    """DVARS: RMS of the voxel-wise temporal difference (Power et al. 2012).

    With ``normalize=True``, each volume is first scaled by its own mean
    (intensity normalization), so the result is in fraction-of-signal units
    (e.g. 0.005 = 0.5% signal change) and is invariant to global intensity
    scaling. If a volume mean is ~0 (degenerate), the raw RMS is returned.
    With ``normalize=False`` (default), the raw RMS difference is returned.
    """
    vol = np.asarray(vol, float)
    prev = np.asarray(prev_vol, float)
    if not normalize:
        return float(np.sqrt(np.mean((vol - prev) ** 2)))
    mv = float(np.mean(vol))
    mp = float(np.mean(prev))
    if abs(mv) < eps or abs(mp) < eps:
        return float(np.sqrt(np.mean((vol - prev) ** 2)))
    return float(np.sqrt(np.mean((vol / mv - prev / mp) ** 2)))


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


def flag_volume(vol, prev_vol, motion_params=None, fd_threshold=0.5, dvars_threshold=0.005):
    """Score one volume against the previous one. Returns a dict with `dvars`
    (intensity-normalized, fraction-of-signal units; Power et al. 2012),
    `dvars_raw` (RMS in raw units), `fd` (None if no motion parameters given)
    and `flagged` (bool). Flagged when dvars > dvars_threshold (default 0.5%
    signal change) or fd > fd_threshold (if motion given)."""
    out = {
        "dvars": dvars(vol, prev_vol, normalize=True),
        "dvars_raw": dvars(vol, prev_vol, normalize=False),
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
