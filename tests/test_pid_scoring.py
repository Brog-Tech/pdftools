import math

import numpy as np
import pytest

from pdftools.pid_tuning.scoring import (
    DEFAULT_OBJECTIVES,
    ScoreSpec,
    StepWindow,
    TrialMetrics,
    pareto_front,
    score_step,
    score_trial,
)

SPEC = ScoreSpec(tolerance=0.5, dwell=60.0, steady_window=60.0, max_gap=3.0)
DT = 1.0


def first_order(prev, target, tau, t):
    return target + (prev - target) * np.exp(-t / tau)


def second_order(prev, target, zeta, wn, t):
    """Underdamped unit step response scaled to prev -> target."""
    wd = wn * math.sqrt(1 - zeta**2)
    phi = math.acos(zeta)
    y = 1 - np.exp(-zeta * wn * t) / math.sqrt(1 - zeta**2) * np.sin(wd * t + phi)
    return prev + (target - prev) * y


def step(prev, target, duration=600.0, ramp=None, index=0, t_start=0.0):
    return StepWindow(index, prev, target, t_start, t_start + duration, ramp)


@pytest.mark.parametrize("prev,target", [(100.0, 110.0), (110.0, 100.0)])
def test_first_order_settling_time_matches_analytic(prev, target):
    tau = 40.0
    t = np.arange(0, 600 + DT, DT)
    m = score_step(t, first_order(prev, target, tau, t), step(prev, target), SPEC)
    expected = tau * math.log(abs(target - prev) / SPEC.tolerance)  # 119.8 s
    assert m.valid and m.settled
    assert expected <= m.settling_time < expected + DT
    assert m.overshoot == 0.0
    assert m.heating == (target > prev)
    assert abs(m.steady_offset) < 1e-3


@pytest.mark.parametrize("prev,target", [(100.0, 120.0), (120.0, 100.0)])
def test_underdamped_overshoot_is_direction_aware(prev, target):
    zeta, wn = 0.3, 0.05
    t = np.arange(0, 600 + 0.1, 0.1)
    y = second_order(prev, target, zeta, wn, t)
    m = score_step(t, y, step(prev, target), SPEC)
    analytic = abs(target - prev) * math.exp(-zeta * math.pi / math.sqrt(1 - zeta**2))
    assert m.overshoot == pytest.approx(analytic, rel=1e-3)
    assert m.overshoot_fraction == pytest.approx(analytic / 20, rel=1e-3)


def test_undershoot_is_not_overshoot():
    # Heating response that stops short of the target: no overshoot.
    t = np.arange(0, 600 + DT, DT)
    y = first_order(100.0, 109.0, 30.0, t)
    m = score_step(t, y, step(100.0, 110.0), SPEC)
    assert m.overshoot == 0.0
    assert not m.settled
    assert m.settling_time_censored == 600.0
    assert m.steady_offset == pytest.approx(-1.0, abs=1e-3)


def test_iae_against_ramped_reference():
    ramp = 6.0  # K/min -> 0.1 K/s, 10 K takes 100 s
    s = step(100.0, 110.0, ramp=ramp)
    t = np.arange(0, 600 + DT, DT)
    assert score_step(t, s.reference(t), s, SPEC).iae == pytest.approx(0.0)
    # Lagging the reference by a constant 0.2 K everywhere gives 0.2 K times
    # the span of the samples in [0, 600) s.
    m = score_step(t, s.reference(t) - 0.2, s, SPEC)
    assert m.iae == pytest.approx(0.2 * 599)
    assert m.mean_abs_error == pytest.approx(0.2)
    # The reference ends at the target and stays there.
    assert s.reference([0, 50, 100, 500]).tolist() == [100, 105, 110, 110]
    cooling = step(110.0, 100.0, ramp=ramp)
    assert cooling.reference([0, 50, 100, 500]).tolist() == [110, 105, 100, 100]


def test_settled_needs_full_dwell_to_end_of_window():
    t = np.arange(0, 600 + DT, DT)
    y = np.full_like(t, 105.0)
    y[t >= 560] = 110.0  # only 40 s in tolerance, dwell is 60 s
    m = score_step(t, y, step(100.0, 110.0), SPEC)
    assert m.valid and not m.settled
    assert math.isnan(m.settling_time)
    # Leaving tolerance after arriving resets the clock.
    y2 = np.full_like(t, 110.0)
    y2[300] = 111.0
    m2 = score_step(t, y2, step(100.0, 110.0), SPEC)
    assert m2.settled and m2.settling_time == 301.0


def test_gaps_and_missing_samples():
    t = np.arange(0, 600 + DT, DT)
    y = np.full_like(t, 110.0)
    y[100] = np.nan  # one missing sample: 2 s gap, allowed
    assert score_step(t, y, step(100.0, 110.0), SPEC).valid
    y[100:110] = np.nan  # 11 s gap
    m = score_step(t, y, step(100.0, 110.0), SPEC)
    assert not m.valid and "gap" in str(m.problem)
    assert math.isnan(m.overshoot)
    # Data stopping early is a gap to the end of the window.
    m = score_step(t[:500], y[:500] * 0 + 110, step(100.0, 110.0), SPEC)
    assert not m.valid
    assert not score_step([], [], step(100.0, 110.0), SPEC).valid


def test_samples_outside_window_are_ignored():
    t = np.arange(-100, 700 + DT, DT)
    y = np.where((t >= 0) & (t <= 600), 110.0, 500.0)
    m = score_step(t, y, step(100.0, 110.0), SPEC)
    assert m.overshoot == 0.0 and m.settled and m.settling_time == 0.0


def _trial(responses):
    """Concatenate per-step responses into one trial trace."""
    ts, ys, steps = [], [], []
    t0 = 0.0
    for k, (prev, target, tau) in enumerate(responses):
        t = np.arange(0, 600, DT)
        ts.append(t0 + t)
        ys.append(first_order(prev, target, tau, t))
        steps.append(step(prev, target, duration=600 - DT, index=k, t_start=t0))
        t0 += 600
    return np.concatenate(ts), np.concatenate(ys), steps


def test_aggregate_keeps_worst_step():
    t, y, steps = _trial([(100, 110, 20), (110, 120, 150), (120, 130, 20)])
    metrics = score_trial(t, y, steps, SPEC)
    s = metrics.summary()
    times = [m.settling_time_censored for m in metrics.steps]
    assert metrics.status == "ok"
    assert s["settling_time_worst"] == max(times)
    assert s["settling_time_worst_step"] == 1
    assert s["settling_time_mean"] < s["settling_time_worst"]
    assert s["iae_total"] == pytest.approx(sum(m.iae for m in metrics.steps))
    assert set(metrics.outcomes()) == set(DEFAULT_OBJECTIVES)


def test_unsettled_and_invalid_status():
    t, y, steps = _trial([(100, 110, 20), (110, 120, 400)])
    metrics = score_trial(t, y, steps, SPEC)
    assert metrics.status == "unsettled" and metrics.n_unsettled == 1
    assert metrics.summary()["settling_time_worst"] == steps[1].duration
    y[700:720] = np.nan
    bad = score_trial(t, y, steps, SPEC)
    assert bad.status == "invalid" and bad.n_invalid == 1
    assert math.isnan(bad.summary()["overshoot_worst"])
    flagged = score_trial(t, first_order(0, 0, 1, t), [], SPEC, problems=["x"])
    assert flagged.status == "invalid"
    assert TrialMetrics(steps=()).status == "invalid"


def test_steady_offset_worst_uses_magnitude():
    t, y, steps = _trial([(100, 110, 20), (110, 120, 20)])
    y[(t >= 500) & (t < 600)] -= 0.3  # step 0 sits 0.3 K low at the end
    y[(t >= 1100)] += 0.1
    s = score_trial(t, y, steps, SPEC).summary()
    assert s["steady_offset_worst"] == pytest.approx(0.3, abs=1e-3)
    assert s["steady_offset_worst_step"] == 0


def test_pareto_front():
    pts = [
        {"a": 1, "b": 5},
        {"a": 2, "b": 2},
        {"a": 3, "b": 3},  # dominated by (2, 2)
        {"a": 5, "b": 1},
        {"a": math.nan, "b": 0},  # unusable
    ]
    assert pareto_front(pts, ["a", "b"]) == [0, 1, 3]
    assert pareto_front([{"a": 1}, {"a": 1}], ["a"]) == [0, 1]
