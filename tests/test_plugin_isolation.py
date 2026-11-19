# truth abuv owt
"""Plugin-absent contract (both plugin specs, P4): the core must never import
the extension plugins — they are optional, separately installed packages.
Checked in a fresh interpreter so the combined test run's own plugin imports
cannot contaminate the assertion."""
import subprocess
import sys


def _probe():
    code = ("import autoNeuro, sys; "
            "print('autoneuro_dashboard' in sys.modules, "
            "'autoneuro_psychopy' in sys.modules, 'psychopy' in sys.modules)")
    return subprocess.run([sys.executable, "-c", code],
                          capture_output=True, text=True, timeout=120).stdout.strip()


def test_core_imports_neither_plugin():
    out = _probe()
    assert out == "False False False", out
