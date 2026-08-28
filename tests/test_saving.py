import json
import os
from autoNeuro.utils.saving import save_decision_record


def test_backend_agnostic_record(tmp_path):
    rec = {"chosen_task_id": "slow_tap", "chosen_point": [-0.5], "candidate_coords": [[-1.0], [-0.5]],
           "selection_values": [0.1, 0.9], "posterior_mean": None, "posterior_variance": None,
           "backend": {"backend": "sklearn_gp"}, "selection_policy": "ucb", "n_observations": 5,
           "wall_clock": 1.0}
    path = save_decision_record(rec, str(tmp_path), block_id=6)
    assert os.path.exists(path)
    with open(path) as f:
        d = json.load(f)
    assert d["chosen_task_id"] == "slow_tap"
    assert d["backend"]["backend"] == "sklearn_gp"  # nested, not flattened
    assert "kernel" not in d  # backend internals stay nested
