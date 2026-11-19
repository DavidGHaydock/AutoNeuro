# truth abuv owt
"""Block-second estimates use the longest task in the space, not the first."""
import yaml

from console.server import Console


def test_block_seconds_is_the_longest_task(tmp_path):
    # two tasks with different block lengths in one space
    (tmp_path / "spaces").mkdir(exist_ok=True)
    space = {"dimensions": ["x"], "tasks": [{"task": "short", "at": [-1.0]}, {"task": "long", "at": [1.0]}]}
    with open(tmp_path / "spaces" / "two.yaml", "w") as f:
        yaml.safe_dump(space, f)
    for tid, dur in (("short", 5.0), ("long", 20.0)):
        folder = tmp_path / "tasks" / tid
        folder.mkdir(parents=True)
        (folder / "stim.png").write_bytes(b"png")
        with open(folder / "manifest.yaml", "w") as f:
            yaml.safe_dump({"task_id": tid, "type": "visual",
                            "stimuli": [{"file": "stim.png", "duration": dur, "isi": 0.0}],
                            "instructions": "", "instructions_duration": 0.0}, f)
    c = Console(repo=tmp_path)
    s = {"dimensions": ["x"], "tasks": [{"task": "short", "at": [-1.0]}, {"task": "long", "at": [1.0]}]}
    assert c.block_seconds(None, s) == 20.0


def test_block_seconds_falls_back_to_library_without_space_tasks(tmp_path):
    (tmp_path / "tasks" / "only").mkdir(parents=True)
    (tmp_path / "tasks" / "only" / "stim.png").write_bytes(b"png")
    with open(tmp_path / "tasks" / "only" / "manifest.yaml", "w") as f:
        yaml.safe_dump({"task_id": "only", "type": "visual",
                        "stimuli": [{"file": "stim.png", "duration": 8.0, "isi": 1.0}],
                        "instructions": "", "instructions_duration": 0.0}, f)
    c = Console(repo=tmp_path)
    assert c.block_seconds(None, {"tasks": []}) == 9.0  # 8 s stimulus + 1 s isi
