"""Optional nitorch-backed volume source — Stage 1 of the nitorch integration review.

Lazy 4-D NIfTI replay via `nitorch.io.map`: one volume in RAM at a time (no eager
whole-run load), with affine / voxel-size metadata per volume so downstream code can
reason about world space. Requires `nitorch` (optional dependency; raises an
informative ImportError when absent). The `(volume, meta)` protocol is identical to
the other volume sources, so the seam is unchanged.
"""
import numpy as np


class NitorchVolumeSource:
    """Lazy 4-D NIfTI replay via nitorch.io.map (Stage 1 of the nitorch integration)."""

    def __init__(self, func_path=None, array4d=None, tr=1.0, block_id=None, events_path=None):
        if func_path is None and array4d is None:
            raise ValueError("provide func_path or array4d")
        self.func_path = func_path
        self.array4d = array4d
        self.tr = tr
        self.block_id = block_id
        self.events_path = events_path
        self._map = None
        self._affine = None
        if func_path is not None:
            try:
                from nitorch import io
            except ImportError as e:  # pragma: no cover - depends on optional dep
                raise ImportError(
                    "NitorchVolumeSource requires nitorch (pip install nitorch). "
                    "Use the offline / directory_watcher / bids_replay sources otherwise.") from e
            self._map = io.map(func_path)
            self._affine = getattr(self._map, "affine", None)
            if self._affine is None and hasattr(io, "affine"):
                try:
                    self._affine = io.affine(func_path)
                except Exception:
                    self._affine = None

    def _n_vols(self):
        if self._map is not None:
            return int(self._map.shape[-1])
        return int(np.asarray(self.array4d).shape[-1])

    def _voxel_size(self):
        try:
            if self._map is not None and hasattr(self._map, "voxel_size"):
                vs = self._map.voxel_size
                return np.asarray(vs, float).tolist()
        except Exception:
            pass
        return None

    def __iter__(self):
        n = self._n_vols()
        for t in range(n):
            if self._map is not None:
                vol = self._map[..., t].fdata()
            else:
                vol = np.asarray(self.array4d)[..., t]
            yield np.asarray(vol), {
                "source": "nitorch",
                "tr": self.tr,
                "volume_idx": t,
                "affine": self._affine,
                "voxel_size": self._voxel_size(),
                "event_label": None,
            }
