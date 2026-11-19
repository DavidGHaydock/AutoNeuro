"""Head motion per block from the realignment parameters, and what to do with high-motion blocks."""
import numpy as np

MOTION_MEASURES = ("fd_max", "fd_mean")
MOTION_ACTIONS = ("none", "drop", "downweight")


def framewise_displacement(motion_params, radius_mm: float = 50.0) -> np.ndarray:
    """Framewise displacement (Power et al. 2012), rotations on a 50 mm sphere."""
    m = np.asarray(motion_params, float).reshape(len(motion_params), -1)
    if len(m) == 0:
        return np.zeros(0)
    d = np.abs(np.diff(m[:, :6], axis=0))
    fd = d[:, :3].sum(axis=1) + radius_mm * d[:, 3:6].sum(axis=1)
    return np.concatenate([[0.0], fd])


def motion_per_block(fd, block_ids, n_blocks: int, measure: str = "fd_max") -> np.ndarray:
    """One motion number per task block 1..n_blocks from the per-volume framewise displacement."""
    if measure not in MOTION_MEASURES:
        raise ValueError(f"measure must be one of {MOTION_MEASURES}")
    fd = np.asarray(fd, float); ids = np.asarray(block_ids).reshape(-1)
    out = np.zeros(n_blocks)
    for b in range(1, n_blocks + 1):
        v = fd[ids == b]
        out[b - 1] = (v.max() if measure == "fd_max" else v.mean()) if len(v) else 0.0
    return out


def motion_rule(per_block, threshold_mm, action: str):
    """Returns (flagged, exclude, noise_scale) per block for drop or downweight."""
    if action not in MOTION_ACTIONS:
        raise ValueError(f"action must be one of {MOTION_ACTIONS}")
    per_block = np.asarray(per_block, float)
    if threshold_mm is None or action == "none":
        return np.zeros(len(per_block), bool), np.zeros(len(per_block), bool), np.ones(len(per_block))
    flagged = per_block > float(threshold_mm)
    exclude = flagged if action == "drop" else np.zeros(len(per_block), bool)
    scale = np.where(flagged & (action == "downweight"), per_block / float(threshold_mm), 1.0)
    return flagged, exclude, scale
