# truth abuv owt
"""SynthSeg segmentation integration (the paper's Online-Methods claim).

Segment the initial EPI volume into grey matter, white matter and CSF with
SynthSeg (Billot et al. 2023), as an optional dependency: the import is lazy
and raises an informative ImportError when synthseg is absent, mirroring the
nitorch volume source. SynthSeg label sets map to GM / WM / CSF via the
standard FreeSurfer-style labels; masks are eroded with scipy's binary
erosion as the paper describes (WM and CSF regressors from eroded masks).
"""
import numpy as np

# FreeSurfer-style SynthSeg labels
_GM = {3, 42}                     # cortex left/right
_WM = {2, 41}                     # cerebral white matter left/right
_CSF = {4, 43, 24, 14, 15, 5, 44}  # lateral/other ventricles, CSF, 3rd/4th


class SynthSegSegmenter:
    name = "synthseg"

    def __init__(self, gm_labels=None, wm_labels=None, csf_labels=None):
        self.gm_labels = set(gm_labels or _GM)
        self.wm_labels = set(wm_labels or _WM)
        self.csf_labels = set(csf_labels or _CSF)

    @staticmethod
    def _import_synthseg():
        try:
            import synthseg  # noqa: F401
            return synthseg
        except ImportError as exc:
            raise ImportError(
                "SynthSegSegmenter selected but the synthseg package is not "
                "installed; install synthseg (Billot et al. 2023) or use an "
                "externally computed segmentation.") from exc

    def segment(self, volume):
        """Run SynthSeg on one 3-D volume; returns a dict of boolean masks
        {gm, wm, csf} in the volume's shape."""
        synthseg = self._import_synthseg()
        labels, _ = synthseg.predict(np.asarray(volume, float))
        labels = np.asarray(labels, int)
        gm = np.isin(labels, list(self.gm_labels))
        wm = np.isin(labels, list(self.wm_labels))
        csf = np.isin(labels, list(self.csf_labels))
        return {"gm": gm, "wm": wm, "csf": csf}


def erode_mask(mask, iterations=1, footprint=None):
    """scipy binary erosion (the paper's WM/CSF masking step)."""
    from scipy.ndimage import binary_erosion
    return binary_erosion(np.asarray(mask, bool), iterations=iterations,
                          structure=footprint)
