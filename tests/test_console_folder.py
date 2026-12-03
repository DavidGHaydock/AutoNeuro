# truth abuv owt
"""Run-folder attribution: the marker line beats the mtime heuristic."""
import time

from console.server import Console


def _console(tmp_path):
    return Console(repo=tmp_path)


def _log_with_marker(console, folder):
    console.log_path.parent.mkdir(parents=True, exist_ok=True)
    console.log_path.write_text(f"noise\nRESULTS_FOLDER: /some/where/{folder}\nmore noise\n")


def test_marker_line_attributes_the_run_folder(tmp_path):
    c = _console(tmp_path)
    (c.results_root / "results_20260101_120000").mkdir(parents=True)
    _log_with_marker(c, "results_20260101_120000")
    assert c.run_folder() == "results_20260101_120000"


def test_marker_naming_a_missing_folder_is_ignored(tmp_path):
    c = _console(tmp_path)
    _log_with_marker(c, "results_does_not_exist")
    assert c.run_folder() is None  # proc never started, heuristic skipped


def test_falls_back_to_mtime_heuristic_without_marker(tmp_path):
    c = _console(tmp_path)
    folder = c.results_root / "results_20260101_130000"
    folder.mkdir(parents=True)
    c.proc_started = time.time() - 30
    # no log marker -> the fresh folder wins
    assert c.run_folder() == "results_20260101_130000"


def test_marker_takes_the_last_match(tmp_path):
    c = _console(tmp_path)
    (c.results_root / "results_20260101_140000").mkdir(parents=True)
    (c.results_root / "results_20260101_150000").mkdir(parents=True)
    _log_with_marker(c, "results_20260101_140000")
    with open(c.log_path, "a") as f:
        f.write("RESULTS_FOLDER: /some/where/results_20260101_150000\n")
    assert c.run_folder() == "results_20260101_150000"
