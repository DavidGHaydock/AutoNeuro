# truth abuv owt
"""The run lock: one live run at a time across console instances."""
import os

import pytest

from console.server import Console


def _console(tmp_path):
    return Console(repo=tmp_path)


def test_acquire_writes_our_pid(tmp_path):
    c = _console(tmp_path)
    c._acquire_run_lock()
    assert c.lock_path.exists()
    assert c.lock_path.read_text().strip() == str(os.getpid())


def test_second_console_refuses_while_locked(tmp_path):
    c1 = _console(tmp_path)
    c2 = _console(tmp_path)
    c1._acquire_run_lock()
    with pytest.raises(RuntimeError, match="another run is in progress"):
        c2._acquire_run_lock()


def test_stale_lock_is_taken_over(tmp_path):
    c = _console(tmp_path)
    c.lock_path.parent.mkdir(exist_ok=True)
    c.lock_path.write_text("999999999")  # a pid that cannot be alive
    c._acquire_run_lock()
    assert c.lock_path.read_text().strip() == str(os.getpid())


def test_corrupt_lock_is_treated_as_stale(tmp_path):
    c = _console(tmp_path)
    c.lock_path.parent.mkdir(exist_ok=True)
    c.lock_path.write_text("not-a-pid")
    c._acquire_run_lock()
    assert c.lock_path.read_text().strip() == str(os.getpid())


def test_release_only_removes_our_own_lock(tmp_path):
    c = _console(tmp_path)
    c.lock_path.parent.mkdir(exist_ok=True)
    c.lock_path.write_text("12345")  # someone else's
    c._release_run_lock()
    assert c.lock_path.exists()  # not ours: left alone
    c.lock_path.write_text(str(os.getpid()))
    c._release_run_lock()
    assert not c.lock_path.exists()


def test_start_refuses_when_another_console_holds_the_lock(tmp_path):
    c1 = _console(tmp_path)
    c2 = _console(tmp_path)
    c1._acquire_run_lock()
    with pytest.raises(RuntimeError, match="another run is in progress"):
        c2.start("any.yaml")
    c1._release_run_lock()
