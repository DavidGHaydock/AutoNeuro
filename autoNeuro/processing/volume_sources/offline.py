"""OfflineVolumeSource — offline 4-D NIfTI replay (the default volume source).

Lazy per-volume iteration over a 4-D NIfTI (nibabel): one volume in RAM at a
time, with affine / voxel-size metadata per volume, so downstream code can
reason about world space. The `(volume, meta)` protocol is identical to the
other volume sources, so the seam is unchanged. This is the nibabel-based
counterpart of `NitorchVolumeSource` (which requires the optional nitorch
dependency).
"""
import numpy as np


class OfflineVolumeSource:
    """Lazy 4-D NIfTI replay via nibabel (one volume in RAM at a time)."""

    name = "offline"

    def __init__(self, func_path=None, array4d=None, tr=1.0, block_id=None, events_path=None):
        if func_path is None and array4d is None:
            raise ValueError("provide func_path or array4d")
        self.func_path = func_path
        self.array4d = array4d
        self.tr = tr
        self.block_id = block_id
        self.events_path = events_path
        self._img = None
        self._affine = None
        if func_path is not None:
            import nibabel as nib
            self._img = nib.load(func_path)
            self._affine = np.asarray(self._img.affine, float)

    def _n_vols(self):
        if self._img is not None:
            return int(self._img.shape[-1])
        return int(np.asarray(self.array4d).shape[-1])

    def _voxel_size(self):
        if self._img is not None:
            return list(self._img.header.get_zooms()[:3])
        return None

    def __iter__(self):
        n = self._n_vols()
        for t in range(n):
            if self._img is not None:
                vol = np.asarray(self._img.dataobj[..., t], float)
            else:
                vol = np.asarray(self.array4d)[..., t]
            yield vol, {
                "source": "offline",
                "tr": self.tr,
                "volume_idx": t,
                "affine": self._affine,
                "voxel_size": self._voxel_size(),
                "event_label": None,
            }
