# truth abuv owt
"""SynthSeg segmentation integration (Materials & Methods, optional segmenter).

Segment the initial EPI volume into grey matter (GM), white matter (WM) and
cerebrospinal fluid (CSF) masks with SynthSeg (Billot et al. 2023) as an
optional dependency: the import is lazy and raises an informative ImportError
when the package is absent, matching the optional-dependency convention used
elsewhere in the toolbox. FreeSurfer-style label sets map to GM / WM / CSF;
the WM and CSF masks are eroded with scipy's binary erosion (the paper's
step to keep the three masks from overlapping) before they are used for
per-volume nuisance means in the GLM.
"""
import numpy as np

# FreeSurfer-style SynthSeg labels
_GM = {3, 42}                      # cortex left/right
_WM = {2, 41}                      # cerebral white matter left/right
_CSF = {4, 43, 24, 14, 15, 5, 44}  # lateral/other ventricles, CSF, 3rd/4th


class SynthSegSegmenter:
    """Optional GM/WM/CSF segmentation of one 3-D volume."""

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
                "SynthSeg segmentation was requested (config.synthseg) but the "
                "synthseg package is not installed; pip install synthseg "
                "(Billot et al. 2023) or provide externally computed masks.") from exc

    def segment(self, volume) -> dict:
        """Run SynthSeg on one 3-D volume; returns boolean masks {gm, wm, csf}
        in the volume's shape."""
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
