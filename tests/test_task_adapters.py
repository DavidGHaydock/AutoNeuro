import os
import numpy as np
from autoNeuro.core.task_adapters import (BatteryMaterialiser, BIDSEventsTaskSource,
                                          CognitiveAtlasEmbedding)


def test_battery_materialiser(tmp_path):
    spec = {
        "dimension_labels": {"dimension_1": "task_type"},
        "tasks": [
            {"task_id": "fast_tap", "stimulus_files": ["fast.png"], "stimulus_durations": [12.0],
             "isis": [1.0], "dimension_values": {"dimension_1": -1.0},
             "instructions": "Tap fast."},
            {"task_id": "rest", "stimulus_files": ["rest.png"], "stimulus_durations": [12.0],
             "isis": [1.0], "dimension_values": {"dimension_1": 0.0}},
        ],
    }
    out = BatteryMaterialiser().materialise(spec)
    assert len(out["bundles"]) == 2
    assert out["task_space_summary"]["dimensions"] == ["dimension_1"]
    b = out["bundles"][0]
    assert b.design_matrix.shape[0] == int(np.ceil(b.total_duration))
    assert b.metadata()["task_id"] == "fast_tap"


def test_bids_events_source(tmp_path):
    ev = tmp_path / "events.tsv"
    ev.write_text("onset\tduration\ttrial_type\n0.0\t10.0\tvisual\n10.5\t10.0\taudio\n")
    src = BIDSEventsTaskSource(str(ev), stimulus_dir=str(tmp_path))
    b = src.materialise()
    assert b.total_duration > 20.0
    assert len(b.stimulus_files) == 2


def test_cognitive_atlas_fallback():
    ca = CognitiveAtlasEmbedding(n_components=2)
    tasks = ["n_back", "stroop", "finger_tapping", "visual_checkerboard", "flanker", "go_nogo"]
    emb = ca.embedding(tasks, use_network=False)
    assert emb.points.shape == (6, 2)
    inc = ca.incidence(tasks, use_network=False)
    assert inc.shape == (6, len(ca.CONCEPTS))
    assert inc.sum() > 0
