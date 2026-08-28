import os
import numpy as np
from autoNeuro.processing.volume_sources import DirectoryWatcherSource, BIDSReplaySource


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
