"""DirectoryWatcherSource - poll a folder for new volume files (.npy/.nii/.nii.gz).
Non-blocking iterator over existing files; watch() adds newly-arrived files (Pyneal/OpenNFT pattern)."""
import glob
import os
import numpy as np


class DirectoryWatcherSource:
    def __init__(self, path, ext=(".npy", ".nii.gz", ".nii"), poll_interval=0.5):
        self.path = path
        self.ext = ext if isinstance(ext, tuple) else (ext,)
        self.poll_interval = poll_interval
        self._seen = set()

    def _files(self):
        out = []
        for e in self.ext:
            out.extend(glob.glob(os.path.join(self.path, f"*{e}")))
        return sorted(out)

    def __iter__(self):
        for f in self._files():
            if f in self._seen:
                continue
            self._seen.add(f)
            yield self._load(f), {"source": "directory_watcher", "path": f}

    @staticmethod
    def _load(path):
        if path.endswith(".npy"):
            return np.load(path)
        try:
            import nibabel as nib
            return nib.load(path).get_fdata()
        except Exception as e:
            raise RuntimeError(f"Load {path} requires nibabel for NIfTI files ({e})")
