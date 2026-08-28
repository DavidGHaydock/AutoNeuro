"""Tests for the optional nitorch-backed volume source (Stage 1 loader).

The nitorch dependency is optional: the suite skips when nitorch is absent, and the
array4d path is exercised regardless. A manual smoke against a real nitorch install
is documented in the changelog for feat/qc-gate.
"""
import numpy as np
import pytest

from autoNeuro.processing.volume_sources.nitorch_source import NitorchVolumeSource


def test_array4d_path_without_nitorch():
    arr = np.random.default_rng(0).normal(0, 1, (4, 4, 4, 3))
    src = NitorchVolumeSource(array4d=arr, tr=1.0)
    vols = [(v, m) for v, m in src]
    assert len(vols) == 3
    assert vols[0][0].shape == (4, 4, 4)
    assert vols[0][1]["source"] == "nitorch"
    assert vols[1][1]["volume_idx"] == 1


def test_requires_path_or_array():
    with pytest.raises(ValueError):
        NitorchVolumeSource()


def test_nifti_path_with_nitorch(tmp_path):
    pytest.importorskip("nitorch")
    import nibabel as nib
    arr = np.random.default_rng(1).normal(0, 1, (4, 4, 4, 3))
    path = tmp_path / "tiny.nii.gz"
    nib.save(nib.Nifti1Image(arr, np.eye(4)), path)
    src = NitorchVolumeSource(func_path=str(path), tr=1.0)
    vols = [(v, m) for v, m in src]
    assert len(vols) == 3
    assert vols[0][0].shape == (4, 4, 4)
    assert vols[0][1]["affine"] is not None
    assert vols[0][1]["voxel_size"] is not None
