# truth abuv owt
"""Plugin-absent contract (both plugin specs, P4): the core must never import
the extension plugins — they are optional, separately installed packages."""
import sys


def test_core_does_not_import_dashboard_plugin():
    import autoNeuro  # noqa: F401
    assert "autoneuro_dashboard" not in sys.modules


def test_core_does_not_import_psychopy_plugin():
    import autoNeuro  # noqa: F401
    assert "autoneuro_psychopy" not in sys.modules
    assert "psychopy" not in sys.modules          # all-channels-or-none (Q3/Q4)
