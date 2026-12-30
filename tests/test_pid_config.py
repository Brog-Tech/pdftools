from dataclasses import replace

import pytest

from pdftools.lakeshore import Lakeshore336RangeSelect
from pdftools.pid_tuning.config import (
    BandSpec,
    Gains,
    OperatorLimits,
    TrialConfig,
    TrialTiming,
    check_gains,
    check_trial,
)

LIMITS = {
    "p": [1, 200],
    "i": [1, 100],
    "d": [0, 50],
    "min_temp": 5,
    "max_temp": 300,
    "max_ramp_rate": 10,
    "heater_ranges": ["RANGE 3"],
    "max_heater_current": 2.0,
    "max_trial_duration": 4 * 3600,
    "overshoot_abort": 5.0,
    "approved_by": "test operator",
}
TIMING = TrialTiming(
    tolerance=0.5,
    dwell=60,
    settle_window=600,
    steady_window=120,
    pre_roll=120,
    reset_timeout=1800,
)


def test_band_heating_and_cooling():
    up = BandSpec(start=100, stop=200, step=20, ramp_rate=5)
    assert up.heating and up.direction == "heating"
    assert up.targets == (120, 140, 160, 180, 200)
    down = BandSpec(start=200, stop=100, step=-25, ramp_rate=5)
    assert not down.heating and down.targets == (175, 150, 125, 100)
    assert (down.lower, down.upper) == (100, 200)
    assert up.ramp_time(20) == 240.0
    back = up.reversed()
    assert back.targets == (180, 160, 140, 120, 100) and not back.heating
    assert back.reversed() == up
    # Floating point steps still end exactly on stop.
    assert BandSpec(start=10, stop=10.3, step=0.1, ramp_rate=1).targets[-1] == 10.3


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"start": 100, "stop": 200, "step": -20}, "positive step"),
        ({"start": 200, "stop": 100, "step": 20}, "negative step"),
        ({"start": 100, "stop": 200, "step": 30}, "whole number"),
        ({"start": 100, "stop": 200, "step": 0}, "must not be 0"),
        ({"start": 100, "stop": 100, "step": 1}, "differ"),
        ({"start": 100, "stop": float("nan"), "step": 1}, "finite"),
    ],
)
def test_band_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BandSpec(ramp_rate=5, **kwargs)
    with pytest.raises(ValueError, match="ramp_rate"):
        BandSpec(start=100, stop=200, step=20, ramp_rate=0)


def test_timing_validation():
    assert TIMING.max_gap == 3.0
    with pytest.raises(ValueError, match="dwell"):
        TrialTiming(1, 700, 600, 60, 700, 100)
    with pytest.raises(ValueError, match="pre_roll"):
        TrialTiming(1, 60, 600, 60, 30, 100)
    with pytest.raises(ValueError, match="steady_window"):
        TrialTiming(1, 60, 600, 700, 60, 100)
    assert TIMING.start_tolerance == TIMING.tolerance and TIMING.start_dwell == 0
    with pytest.raises(ValueError, match="start_tolerance"):
        replace(TIMING, start_tolerance=2 * TIMING.tolerance)
    with pytest.raises(ValueError, match="start_dwell"):
        replace(TIMING, start_dwell=TIMING.reset_timeout)


def test_limits_have_no_defaults_and_name_what_is_missing():
    partial = {k: v for k, v in LIMITS.items() if k not in ("p", "overshoot_abort")}
    with pytest.raises(ValueError) as e:
        OperatorLimits.from_mapping(partial | {"typo": 1})
    message = str(e.value)
    assert "missing p" in message and "missing overshoot_abort" in message
    assert "unknown key 'typo'" in message
    limits = OperatorLimits.from_mapping(LIMITS)
    assert limits.heater_ranges == frozenset({Lakeshore336RangeSelect.RANGE3})
    assert limits.to_dict()["heater_ranges"] == ["RANGE 3"]


@pytest.mark.parametrize(
    "change,match",
    [
        ({"p": [0.01, 10]}, "336 accepts"),
        ({"d": [0, 500]}, "336 accepts"),
        ({"min_temp": 400}, "below max_temp"),
        ({"heater_ranges": ["OFF"]}, "OFF"),
        ({"approved_by": " "}, "approving operator"),
        ({"overshoot_abort": 0}, "overshoot_abort"),
    ],
)
def test_limits_validation(change, match):
    with pytest.raises(ValueError, match=match):
        OperatorLimits.from_mapping(LIMITS | change)


def test_check_trial_and_gains():
    limits = OperatorLimits.from_mapping(LIMITS)
    config = TrialConfig(BandSpec(100, 200, 20, 5), TIMING)
    check_trial(config, limits, cryostat_min_temp=5, cryostat_max_temp=550)
    assert config.max_duration() == 1800 + 120 + 5 * (240 + 600)

    with pytest.raises(ValueError, match="outside the allowed"):
        check_trial(
            TrialConfig(BandSpec(250, 350, 50, 5), TIMING),
            limits,
            cryostat_min_temp=5,
            cryostat_max_temp=550,
        )
    with pytest.raises(ValueError, match="outside the allowed"):
        check_trial(config, limits, cryostat_min_temp=5, cryostat_max_temp=150)
    with pytest.raises(ValueError, match="ramp_rate"):
        check_trial(
            TrialConfig(BandSpec(100, 200, 20, 50), TIMING),
            limits,
            cryostat_min_temp=5,
            cryostat_max_temp=550,
        )
    with pytest.raises(ValueError, match="approved 60 s"):
        check_trial(
            config,
            OperatorLimits.from_mapping(LIMITS | {"max_trial_duration": 60}),
            cryostat_min_temp=5,
            cryostat_max_temp=550,
        )
    check_gains(Gains(50, 10, 0), limits)
    with pytest.raises(ValueError, match="P=500"):
        check_gains(Gains(500, 10, 0), limits)


def test_gains_rounded():
    assert Gains(8.640896, 2.971252, 15.841875).rounded() == Gains(8.6, 3.0, 15.8)


def test_gains_isclose():
    assert Gains(50, 10, 1).isclose(50.04, 10, 1, abs_tol=0.05)
    assert not Gains(50, 10, 1).isclose(50.1, 10, 1, abs_tol=0.05)
    with pytest.raises(ValueError, match="finite"):
        Gains(float("inf"), 1, 1)
