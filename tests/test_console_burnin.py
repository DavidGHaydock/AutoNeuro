# truth abuv owt
"""Save-time burn-in validation: burn-in tasks must exist in the referenced space."""
import os

import pytest
import yaml

from console.server import Console


def _console_with_space(tmp_path, tasks=("a", "b")):
    (tmp_path / "spaces").mkdir(exist_ok=True)
    space = {"dimensions": ["x"], "tasks": [{"task": t, "at": [float(i)]} for i, t in enumerate(tasks)]}
    with open(tmp_path / "spaces" / "test.yaml", "w") as f:
        yaml.safe_dump(space, f)
    return Console(repo=tmp_path), space


def _cfg(burn_in):
    return {"space": "../spaces/test.yaml",
            "agent": {"name": "gp", "params": {}},
            "metric": {"name": "two_regions_glm_diff", "params": {}},
            "run": {"burn_in": list(burn_in)},
            "modality": {}, "presentation": {}}


def test_save_config_accepts_valid_burn_in(tmp_path):
    start = os.getcwd()
    try:
        console, _ = _console_with_space(tmp_path)
        console.save_config("ok.yaml", _cfg(["a", "b"]))
        assert (tmp_path / "configs" / "ok.yaml").exists()
    finally:
        os.chdir(start)


def test_save_config_rejects_burn_in_not_in_space(tmp_path):
    start = os.getcwd()
    try:
        console, _ = _console_with_space(tmp_path)
        with pytest.raises(ValueError, match="burn-in tasks not in the space"):
            console.save_config("bad.yaml", _cfg(["a", "zzz"]))
        assert not (tmp_path / "configs" / "bad.yaml").exists()
    finally:
        os.chdir(start)


def test_save_config_rejects_unreadable_space(tmp_path):
    start = os.getcwd()
    try:
        console, _ = _console_with_space(tmp_path)
        with pytest.raises(ValueError, match="cannot be read"):
            console.save_config("bad2.yaml", {"space": "../spaces/nope.yaml",
                                              "agent": {"name": "gp", "params": {}},
                                              "metric": {"name": "two_regions_glm_diff", "params": {}},
                                              "run": {"burn_in": ["a"]},
                                              "modality": {}, "presentation": {}})
    finally:
        os.chdir(start)


def test_no_burn_in_skips_the_check(tmp_path):
    start = os.getcwd()
    try:
        console, _ = _console_with_space(tmp_path)
        cfg = _cfg([])
        del cfg["run"]["burn_in"]
        console.save_config("noburn.yaml", cfg)
        assert (tmp_path / "configs" / "noburn.yaml").exists()
    finally:
        os.chdir(start)
