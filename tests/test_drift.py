# truth abuv owt
"""Tests for the stream-level drift monitor — roadmap B4."""
import numpy as np
import pytest

from autoNeuro.search.drift import PageHinkley, DriftMonitor


def test_ph_flags_step_change():
    rng = np.random.default_rng(0)
    ph = PageHinkley(delta=0.05, lam=10.0, min_obs=5)
    flagged = False
    for _ in range(60):
        flagged = ph.update(rng.normal(0.0, 0.2))
        if flagged:
            break
    assert not flagged  # stationary stream: no flag
    flagged = False
    for _ in range(60):
        flagged = ph.update(rng.normal(1.5, 0.2))  # regime shift up
        if flagged:
            break
    assert flagged


def test_ph_validates_parameters():
    with pytest.raises(ValueError):
        PageHinkley(delta=0.0)
    with pytest.raises(ValueError):
        PageHinkley(lam=-1.0)


def test_monitor_records_regimes():
    rng = np.random.default_rng(1)
    mon = DriftMonitor(delta=0.05, lam=10.0, min_obs=5)
    verdicts = [mon.update(rng.normal(0.0, 0.2)) for _ in range(30)]
    assert all(v["changed"] is False for v in verdicts)
    v = mon.update(5.0)          # a single large jump
    verdicts2 = [mon.update(5.0 + rng.normal(0, 0.05)) for _ in range(20)]
    assert any(x["changed"] for x in [v] + verdicts2)
    assert len(mon.regimes) >= 1
    rec = mon.regimes[0]
    assert set(rec) == {"changed", "block", "mean_before", "value_at_flag", "direction"}
    assert rec["direction"] == 1        # the shift was upward
    assert rec["block"] <= 51


def test_monitor_detects_downward_drift():
    rng = np.random.default_rng(2)
    mon = DriftMonitor(delta=0.05, lam=10.0, min_obs=5)
    for _ in range(25):
        mon.update(rng.normal(0.0, 0.2))
    down = [mon.update(rng.normal(-2.0, 0.2)) for _ in range(30)]
    assert any(v["changed"] for v in down)
    assert mon.regimes[-1]["direction"] == -1


def test_detector_reset_restarts_baseline():
    rng = np.random.default_rng(3)
    ph = PageHinkley(delta=0.05, lam=10.0, min_obs=5)
    for _ in range(25):
        ph.update(rng.normal(0.0, 0.2))
    flagged = False
    for _ in range(30):
        flagged = ph.update(rng.normal(2.0, 0.2))
        if flagged:
            break
    assert flagged
    assert ph.n <= 30  # restarted after the flag, not accumulated forever
