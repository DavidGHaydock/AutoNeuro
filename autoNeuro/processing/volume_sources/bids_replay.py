"""BIDSReplaySource - replay a 4-D BIDS run volume-by-volume at the true TR, with events.tsv
driving block labels . Accepts a preloaded 4-D array (tests) or a path (needs nibabel)."""
import os
import time
import numpy as np


class BIDSReplaySource:
    def __init__(self, func_path=None, events_path=None, array4d=None, tr=1.0, block_id=None):
        self.func_path = func_path
        self.events_path = events_path
        self.array4d = array4d
        self.tr = tr
        self.block_id = block_id  # optional static label

    def _array(self):
        if self.array4d is not None:
            return self.array4d
        import nibabel as nib
        return nib.load(self.func_path).get_fdata()

    def __iter__(self):
        arr = self._array()
        n = arr.shape[-1]
        events = self._events()
        for t in range(n):
            label = self._label_at(events, t)
            yield arr[..., t], {"source": "bids_replay", "tr": self.tr, "block_id": self.block_id,
                                "event_label": label, "volume_idx": t}

    def _events(self):
        if self.events_path is None:
            return []
        out = []
        with open(self.events_path) as f:
            header = f.readline().strip().split("	")
            for line in f:
                parts = line.strip().split("	")
                if len(parts) >= 3:
                    out.append({"onset": float(parts[0]), "duration": float(parts[1]),
                                "trial_type": parts[2]})
        return out

    @staticmethod
    def _label_at(events, t):
        for e in events:
            if e["onset"] <= t < e["onset"] + e["duration"]:
                return e["trial_type"]
        return "rest"
