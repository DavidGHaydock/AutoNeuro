import os
import numpy as np
import pytest
from autoNeuro.processing.volume_sources import (
    DirectoryWatcherSource, BIDSReplaySource, OfflineVolumeSource,
    VOLUME_SOURCE_REGISTRY, get_volume_source,
)


def test_volume_source_registry():
    assert set(VOLUME_SOURCE_REGISTRY) == {"offline", "directory_watcher", "bids_replay",
                                            "nitorch", "gadgetron"}
    src = get_volume_source("offline", array4d=np.ones((4, 4, 4, 2)))
    assert isinstance(src, OfflineVolumeSource)
    with pytest.raises(ValueError):
        get_volume_source("does_not_exist")


def test_offline_nifti_replay(tmp_path):
    import nibabel as nib
    arr = np.random.default_rng(7).normal(100, 1, (6, 6, 6, 3))
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    path = tmp_path / "run.nii.gz"
    nib.save(nib.Nifti1Image(arr, aff), path)
    src = OfflineVolumeSource(func_path=str(path), tr=1.0)
    vols = [(v, m) for v, m in src]
    assert len(vols) == 3
    assert vols[0][0].shape == (6, 6, 6)
    assert np.allclose(np.asarray(vols[0][1]["affine"]), aff)
    assert vols[0][1]["voxel_size"] == [2.0, 2.0, 2.0]
    assert np.allclose(vols[2][0], arr[..., 2])


def test_directory_watcher(tmp_path):
    for i in range(3):
        np.save(os.path.join(tmp_path, f"vol{i}.npy"), np.ones((4, 4, 4)) * i)
    src = DirectoryWatcherSource(str(tmp_path), ext=".npy")
    vols = [v for v, m in src]
    assert len(vols) == 3
    assert vols[2][0, 0, 0] == 2.0


def test_bids_replay(tmp_path):
    arr = np.random.default_rng(0).normal(size=(8, 8, 4, 6))
    ev = tmp_path / "events.tsv"
    ev.write_text("onset\tduration\ttrial_type\n0\t2\ttaskA\n3\t2\ttaskB\n")
    src = BIDSReplaySource(array4d=arr, events_path=str(ev), tr=1.0)
    vols = list(src)
    assert len(vols) == 6
    assert vols[0][1]["event_label"] == "taskA"   # t=0 in [0,2)
    assert vols[2][1]["event_label"] == "rest"      # t=2 gap
    assert vols[3][1]["event_label"] == "taskB"     # t=3 in [3,5)
    assert vols[5][1]["event_label"] == "rest"      # t=5 after events
