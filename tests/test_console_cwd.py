# truth abuv owt
"""The console pins its working directory to the repo it serves."""
import os
from pathlib import Path

from console.server import Console

REPO = Path(__file__).resolve().parents[1]


def test_console_chdirs_to_its_repo(tmp_path):
    start = os.getcwd()
    try:
        os.chdir(tmp_path)  # simulate being launched from an unrelated folder
        console = Console(repo=REPO)
        assert os.getcwd() == str(REPO)
        assert console.repo == REPO
    finally:
        os.chdir(start)


def test_console_keeps_repo_absolute_when_given_relative(tmp_path):
    start = os.getcwd()
    try:
        os.chdir(tmp_path)
        console = Console(repo=Path("."))
        assert console.repo == tmp_path
        assert os.getcwd() == str(tmp_path)
    finally:
        os.chdir(start)
