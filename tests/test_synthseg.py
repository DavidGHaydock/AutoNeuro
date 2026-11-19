# truth abuv owt
"""Tests for the SynthSeg integration (optional dependency; mocked predict)."""
import numpy as np
import pytest

from autoNeuro.processing.synthseg import SynthSegSegmenter, erode_mask


class _FakeSynthSeg:
    @staticmethod
    def predict(volume):
        vol = np.asarray(volume, float)
        labels = np.full(vol.shape, 0, dtype=int)
        labels[0:4, :, :] = 3    # GM block
        labels[4:8, :, :] = 2    # WM block
        labels[8:10, :, :] = 24  # CSF block
        return labels, None


def test_segment_maps_labels_to_masks(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "synthseg", _FakeSynthSeg)
    seg = SynthSegSegmenter()
    masks = seg.segment(np.zeros((12, 6, 6)))
    assert masks["gm"].sum() == 4 * 6 * 6
    assert masks["wm"].sum() == 4 * 6 * 6
    assert masks["csf"].sum() == 2 * 6 * 6


def test_missing_synthseg_raises_informative_error():
    seg = SynthSegSegmenter()
    with pytest.raises(ImportError, match="synthseg package is not installed"):
        seg._import_synthseg()


def test_erode_mask_shrinks():
    mask = np.zeros((7, 7), bool)
    mask[2:5, 2:5] = True
    eroded = erode_mask(mask, iterations=1)
    assert eroded.sum() == 1  # only the centre survives one 3x3 erosion
