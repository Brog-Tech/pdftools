import threading
import time
from collections import defaultdict
from dataclasses import replace

import bluesky.plan_stubs as bps
import numpy as np
import pytest
from bluesky.run_engine import RunEngine, RunEngineResult
from bluesky.utils import RequestAbort, RunEngineInterrupted
from bluesky_tiled_plugins import TiledWriter
from ophyd_async.core import (
    callback_on_mock_put,
    get_mock_put,
    init_devices,
    set_mock_value,
)

from pdftools.lakeshore import (
    Cryostat,
    Lakeshore336,
    Lakeshore336LoopInput,
    Lakeshore336LoopMode,
    Lakeshore336RangeSelect,
    Lakeshore336Switch,
)
from pdftools.pid_tuning.config import (
    BandSpec,
    Gains,
    OperatorLimits,
    TrialConfig,
    TrialTiming,
)
from pdftools.pid_tuning.plans import (
    TrialAborted,
    TrialResult,
    band_trial,
    condition_problems,
    result_from_run,
    safety_problem,
)
from pdftools.pid_tuning.scoring import StepWindow

LIMITS = OperatorLimits(
    p=(1, 200),
    i=(1, 100),
    d=(0, 50),
    min_temp=5,
    max_temp=300,
    max_ramp_rate=1200,
    heater_ranges=frozenset({Lakeshore336RangeSelect.RANGE3}),
    max_heater_current=2.0,
    max_trial_duration=30,
    overshoot_abort=5.0,
    approved_by="test",
)
# Fast, time-compressed timing for mock hardware: 5 K steps ramp in 0.25 s.
TIMING = TrialTiming(
    tolerance=0.5,
    dwell=0.1,
    settle_window=0.3,
    steady_window=0.1,
    pre_roll=0.2,
    reset_timeout=2.0,
    sample_period=0.03,
    max_gap=0.5,
)
HEATING = TrialConfig(BandSpec(start=100, stop=110, step=5, ramp_rate=1200), TIMING)
COOLING = TrialConfig(BandSpec(start=110, stop=100, step=-5, ramp_rate=1200), TIMING)
CANDIDATE = Gains(40, 8, 2)


@pytest.fixture
async def cryostat() -> Cryostat:
    async with init_devices(mock=True):
        lake = Lakeshore336("Test{LS336:1", name="lake")
        cryostat = Cryostat(
            lake.create_loop(1, lake.input_c, settle_time=0.05), name="cryostat"
        )
    loop = cryostat.loop
    set_mock_value(loop.loop_in_rb, Lakeshore336LoopInput.C)
    set_mock_value(loop.loop_mode, Lakeshore336LoopMode.PID)
    set_mock_value(loop.enbl, Lakeshore336Switch.ON)
    set_mock_value(loop.ramp_enbl, Lakeshore336Switch.ON)
    set_mock_value(loop.range, Lakeshore336RangeSelect.RANGE3)
    set_mock_value(loop.maxi, 1.0)
    set_mock_value(loop.ramp, 2.0)
    set_mock_value(lake.input_c.temp, 100.0)
    return cryostat


def run(RE: RunEngine, plan) -> RunEngineResult:
    """RE(plan) with call_returns_result=True, typed for pyright."""
    result = RE(plan)
    assert isinstance(result, RunEngineResult)
    return result


def record_documents(RE: RunEngine) -> dict[str, list]:
    docs: dict[str, list] = defaultdict(list)
    RE.subscribe(lambda name, doc: docs[name].append(doc))
    return docs


def gain_writes(cryostat: Cryostat) -> list[tuple[float, float, float]]:
    loop = cryostat.loop
    puts = [get_mock_put(s).call_args_list for s in (loop.p, loop.i, loop.d)]
    return [tuple(c.args[0] for c in calls) for calls in zip(*puts, strict=True)]


@pytest.mark.parametrize("config", [HEATING, COOLING], ids=["heating", "cooling"])
async def test_band_trial_runs_whole_band(RE: RunEngine, cryostat: Cryostat, config):
    loop = cryostat.loop
    band = config.band
    set_mock_value(cryostat.loop_input.temp, band.start + 3 * band.step)
    docs = record_documents(RE)

    plan = band_trial(cryostat, config, LIMITS, CANDIDATE, trial_id="t1")
    result = run(RE, plan).plan_result

    # One run, tied to the result, with the trial described in its start doc.
    (start,) = docs["start"]
    assert result.run_uid == start["uid"]
    meta = start["pid_tuning"]
    assert meta["trial_id"] == "t1" and meta["gains"] == [40, 8, 2]
    assert meta["config"]["targets"] == list(band.targets)
    assert docs["stop"][0]["exit_status"] == "success"
    streams = {d["name"] for d in docs["descriptor"]}
    assert streams == {
        "reset",
        "pre_roll",
        "primary",
        "step_scores",
        "trial_scores",
    }

    # Every step observed for its full window and scored.
    assert [s.target for s in result.steps] == list(band.targets)
    for s in result.steps:
        assert s.duration == pytest.approx(config.step_window(band.step))
    metrics = result.score()
    assert metrics.status == "ok", metrics
    assert all(m.heating == band.heating for m in metrics.steps)
    assert result.problems() == []

    # Cleanup: settings restored, approved gains back, scheduling back on.
    assert await loop.ramp.get_value() == 2.0
    assert await loop.tolerance.get_value() == 0.1
    assert await loop.settle_time.get_value() == 0.05
    assert await cryostat.auto_pid.get_value() is True
    final = await loop.sp.get_value()
    assert final == band.stop
    expected = cryostat.scheduled_pids(final, band.heating)
    assert gain_writes(cryostat)[-1] == expected


async def test_candidate_gains_not_overwritten_by_schedule(
    RE: RunEngine, cryostat: Cryostat
):
    result = run(RE, band_trial(cryostat, HEATING, LIMITS, CANDIDATE)).plan_result
    writes = gain_writes(cryostat)
    # reset (approved) -> candidate -> cleanup (approved); nothing in between.
    reset = cryostat.scheduled_pids(100, False)
    assert writes == [reset, CANDIDATE.as_tuple(), cryostat.scheduled_pids(110, True)]
    primary = result.samples["primary"]
    assert set(primary["p"]) == {40} and set(primary["i"]) == {8}


async def test_gain_change_during_trial_invalidates_it(
    RE: RunEngine, cryostat: Cryostat
):
    loop = cryostat.loop

    def meddle(value: float) -> None:
        set_mock_value(cryostat.loop_input.temp, value)
        if value == 110:
            set_mock_value(loop.p, 99.0)  # something else rewrote the gains

    callback_on_mock_put(loop.sp, meddle)
    result = run(RE, band_trial(cryostat, HEATING, LIMITS, CANDIDATE)).plan_result
    problems = result.problems()
    assert len(problems) == 1 and "step 1" in problems[0]
    assert result.score().status == "invalid"


async def test_baseline_uses_schedule(RE: RunEngine, cryostat: Cryostat):
    result = run(RE, band_trial(cryostat, HEATING, LIMITS, None)).plan_result
    assert result.gain_mode == "schedule"
    assert set(result.expected_gains) == {Gains(*cryostat.scheduled_pids(105, True))}
    assert result.problems() == []
    assert result.score().status == "ok"


def baseline_with_gains(cryostat: Cryostat, change_at: float | None) -> TrialResult:
    """A 130-145 K baseline whose readbacks change `change_at` s into step 3."""
    timing = TrialTiming(
        tolerance=2,
        dwell=5,
        settle_window=10,
        steady_window=5,
        pre_roll=20,
        reset_timeout=1800,
    )
    config = TrialConfig(BandSpec(start=130, stop=145, step=3, ramp_rate=6), timing)
    targets = config.band.targets
    steps = tuple(
        StepWindow(k, tgt - 3, tgt, 40.0 * k, 40.0 * (k + 1), 6)
        for k, tgt in enumerate(targets)
    )
    t = np.arange(0.0, 200.0)
    new = t >= (np.inf if change_at is None else 120 + change_at)
    return TrialResult(
        trial_id="t",
        run_uid="u",
        suggestion_id=None,
        gains=None,
        expected_gains=tuple(
            Gains(*cryostat.scheduled_pids(tgt, True)) for tgt in targets
        ),
        config=config,
        conditions={},
        reset_duration=0.0,
        steps=steps,
        samples={
            "pre_roll": {
                "time": np.array([-1.0]),
                "p": np.array([50.0]),
                "i": np.array([10.0]),
                "d": np.array([1.0]),
            },
            "primary": {
                "time": t,
                "p": np.where(new, 25.0, 50.0),
                "i": np.where(new, 6.0, 10.0),
                "d": np.where(new, 3.0, 1.0),
            },
        },
    )


async def test_schedule_change_allows_readback_lag(cryostat: Cryostat):
    result = baseline_with_gains(cryostat, change_at=5)
    assert result.problems() == []
    # One gain arriving before the others is still catching up.
    result.samples["primary"]["p"][122:] = 25.0
    assert result.problems() == []
    # A value that is neither the old nor the new gain is not lag.
    result.samples["primary"]["p"][122] = 99.0
    assert "step 3: gains read (99, 10, 1)" in result.problems()[0]


@pytest.mark.parametrize("change_at", [15, None], ids=["late", "never"])
async def test_schedule_change_that_does_not_arrive(cryostat: Cryostat, change_at):
    problems = baseline_with_gains(cryostat, change_at).problems()
    assert "step 3: gains read (50, 10, 1) 11.0 s into the step" in problems[0]


async def test_overshoot_aborts_and_cleans_up(RE: RunEngine, cryostat: Cryostat):
    loop = cryostat.loop

    def overshoot(value: float) -> None:
        # Fine during reset; 8 K past the first target is beyond the 5 K limit.
        set_mock_value(cryostat.loop_input.temp, value + (8 if value == 105 else 0))

    callback_on_mock_put(loop.sp, overshoot)
    docs = record_documents(RE)
    with pytest.raises(TrialAborted, match="safety") as e:
        RE(band_trial(cryostat, HEATING, LIMITS, CANDIDATE))
    assert e.value.kind == "safety"
    assert docs["stop"][0]["exit_status"] == "fail"
    assert "past target" in docs["stop"][0]["reason"]
    # Back to start with approved gains for the way down, settings restored.
    assert await loop.sp.get_value() == 100
    assert gain_writes(cryostat)[-1] == cryostat.scheduled_pids(100, False)
    assert await cryostat.auto_pid.get_value() is True
    assert await loop.ramp.get_value() == 2.0
    assert await loop.range.get_value() == Lakeshore336RangeSelect.RANGE3


async def test_heater_off_on_abort(RE: RunEngine, cryostat: Cryostat):
    callback_on_mock_put(
        cryostat.loop.sp,
        lambda v: set_mock_value(cryostat.loop_input.temp, v + (8 if v == 105 else 0)),
    )
    config = TrialConfig(HEATING.band, TIMING, on_abort="heater_off")
    with pytest.raises(TrialAborted):
        RE(band_trial(cryostat, config, LIMITS, CANDIDATE))
    assert await cryostat.loop.range.get_value() == Lakeshore336RangeSelect.OFF


async def test_bad_setup_refused_before_any_write(RE: RunEngine, cryostat: Cryostat):
    loop = cryostat.loop
    set_mock_value(loop.range, Lakeshore336RangeSelect.RANGE1)
    set_mock_value(loop.loop_in_rb, Lakeshore336LoopInput.A)
    docs = record_documents(RE)
    with pytest.raises(TrialAborted, match="conditions") as e:
        RE(band_trial(cryostat, HEATING, LIMITS, CANDIDATE))
    assert "RANGE 1" in e.value.reason and "input A" in e.value.reason
    assert not docs["start"]
    for sig in (loop.sp, loop.p, loop.ramp, loop.range):
        get_mock_put(sig).assert_not_called()


async def test_out_of_bounds_gains_refused_before_any_write(
    RE: RunEngine, cryostat: Cryostat
):
    with pytest.raises(ValueError, match="P=500"):
        RE(band_trial(cryostat, HEATING, LIMITS, Gains(500, 8, 2)))
    get_mock_put(cryostat.loop.sp).assert_not_called()


async def test_failed_pre_roll_aborts_trial(RE: RunEngine, cryostat: Cryostat):
    # Reset arrives, then the temperature drifts off once candidate gains are on.
    loop = cryostat.loop

    def drift(value: float) -> None:
        set_mock_value(cryostat.loop_input.temp, value)

    callback_on_mock_put(loop.sp, drift)
    callback_on_mock_put(
        loop.p,
        lambda v: set_mock_value(cryostat.loop_input.temp, 102.0) if v == 40 else None,
    )
    with pytest.raises(TrialAborted, match="initial_condition"):
        RE(band_trial(cryostat, HEATING, LIMITS, CANDIDATE))
    assert await loop.sp.get_value() == 100


async def test_failed_reset_aborts_trial(RE: RunEngine, cryostat: Cryostat):
    # The temperature never follows the setpoint, so the reset cannot settle.
    callback_on_mock_put(cryostat.loop.sp, lambda v: None)
    set_mock_value(cryostat.loop_input.temp, 120.0)
    with pytest.raises(TrialAborted, match="reset"):
        RE(band_trial(cryostat, HEATING, LIMITS, CANDIDATE))
    # Candidate gains were never written.
    assert CANDIDATE.as_tuple() not in gain_writes(cryostat)
    assert await cryostat.loop.sp.get_value() == 100
    assert await cryostat.auto_pid.get_value() is True


async def test_conditions_must_match_earlier_trials(RE: RunEngine, cryostat: Cryostat):
    first = run(RE, band_trial(cryostat, HEATING, LIMITS, CANDIDATE)).plan_result
    set_mock_value(cryostat.loop.maxi, 1.5)
    with pytest.raises(TrialAborted, match="heater_max_current"):
        RE(
            band_trial(
                cryostat,
                HEATING,
                LIMITS,
                CANDIDATE,
                expected_conditions=first.conditions,
            )
        )


def follow(plan, cryostat: Cryostat, later: list[tuple[float, float]]):
    """Run `plan`, setting the temperature to each (time, value) once it is due."""
    msg = next(plan)
    while True:
        for item in [i for i in later if time.time() >= i[0]]:
            later.remove(item)
            set_mock_value(cryostat.loop_input.temp, item[1])
        try:
            msg = plan.send((yield msg))
        except StopIteration as stop:
            return stop.value


def interrupt_after(plan, n_msgs: int, exc: BaseException):
    """Throw `exc` into `plan` after `n_msgs`, as RunEngine.abort() does."""
    msg = next(plan)
    count = 0
    while True:
        count += 1
        try:
            if count == n_msgs:
                msg = plan.throw(exc)
                continue
            reply = yield msg
        except Exception as e:  # pass RunEngine errors through
            msg = plan.throw(e)
            continue
        try:
            msg = plan.send(reply)
        except StopIteration as stop:
            return stop.value


async def test_cancelled_trial_cleans_up(RE: RunEngine, cryostat: Cryostat):
    docs = record_documents(RE)
    plan = band_trial(cryostat, HEATING, LIMITS, CANDIDATE)
    # The RunEngine reports an operator abort rather than raising it.
    outcome = run(RE, interrupt_after(plan, 60, RequestAbort()))
    assert outcome.exit_status == "abort"
    assert docs["stop"][0]["exit_status"] == "abort"
    assert await cryostat.auto_pid.get_value() is True
    assert await cryostat.loop.sp.get_value() == 100
    assert gain_writes(cryostat)[-1] == cryostat.scheduled_pids(100, True)


async def test_abort_during_move_still_restores_gains(
    RE: RunEngine, cryostat: Cryostat
):
    """Ctrl-C twice then RE.abort(), while a cryostat move is in progress."""

    def pause_mid_step(value: float) -> None:
        if value == 105:  # never arrives, so the move is still running
            threading.Timer(0.1, RE.request_pause, kwargs={"defer": False}).start()
        else:
            set_mock_value(cryostat.loop_input.temp, value)

    callback_on_mock_put(cryostat.loop.sp, pause_mid_step)
    with pytest.raises(RunEngineInterrupted):
        RE(band_trial(cryostat, HEATING, LIMITS, CANDIDATE))
    RE.abort()
    assert gain_writes(cryostat)[-1] == cryostat.scheduled_pids(100, True)
    assert await cryostat.loop.sp.get_value() == 100
    assert await cryostat.auto_pid.get_value() is True
    assert await cryostat.loop.ramp.get_value() == 2.0


async def test_abort_during_cleanup_still_restores_gains(
    RE: RunEngine, cryostat: Cryostat
):
    """The trial has finished; the abort lands on cleanup's first write."""

    def abort_in_cleanup(plan):
        msg = next(plan)
        while True:
            if msg.command == "set" and msg.obj is cryostat.loop.ramp:
                if msg.args[0] == 2.0:  # the saved ramp rate being put back
                    msg = plan.throw(RequestAbort())
                    break
            msg = plan.send((yield msg))
        yield msg
        yield from plan

    plan = band_trial(cryostat, HEATING, LIMITS, CANDIDATE)
    outcome = run(RE, abort_in_cleanup(plan))
    assert outcome.exit_status == "abort"
    assert gain_writes(cryostat)[-1] != CANDIDATE.as_tuple()
    assert await cryostat.loop.sp.get_value() == 100
    assert await cryostat.auto_pid.get_value() is True
    assert await cryostat.loop.ramp.get_value() == 2.0


async def test_stop_request_restores_gains(RE: RunEngine, cryostat: Cryostat):
    def requested() -> bool:
        return get_mock_put(cryostat.loop.sp).call_args.args[0] == 105

    with pytest.raises(TrialAborted, match="stopped"):
        RE(band_trial(cryostat, HEATING, LIMITS, CANDIDATE, stop_requested=requested))
    assert CANDIDATE.as_tuple() in gain_writes(cryostat)
    assert gain_writes(cryostat)[-1] != CANDIDATE.as_tuple()
    assert await cryostat.loop.sp.get_value() == 100


def test_safety_problem():
    assert safety_problem(104.0, 100, True, LIMITS) is None
    assert "past target" in str(safety_problem(106.0, 100, True, LIMITS))
    assert safety_problem(96.0, 100, True, LIMITS) is None  # undershoot is fine
    assert "past target" in str(safety_problem(94.0, 100, False, LIMITS))
    # Holding still: both ways count.
    assert "past target" in str(safety_problem(106.0, 100, None, LIMITS))
    assert "past target" in str(safety_problem(94.0, 100, None, LIMITS))
    assert "outside" in str(safety_problem(301.0, None, True, LIMITS))
    assert safety_problem(float("nan"), 100, True, LIMITS) is None


async def test_condition_problems(cryostat: Cryostat):
    ok = {
        "input": "C",
        "loop_mode": "PID",
        "loop_enabled": "ON",
        "ramp_enabled": "ON",
        "heater_range": "RANGE 3",
        "heater_max_current": 1.0,
        "heater_resistance": "25 OHM",
    }
    assert condition_problems(ok, cryostat, LIMITS) == []
    bad = ok | {"ramp_enabled": "OFF", "heater_max_current": 3.0}
    assert len(condition_problems(bad, cryostat, LIMITS)) == 2


async def test_rescore_from_tiled(RE: RunEngine, cryostat: Cryostat, tiled_client):
    _, client = tiled_client
    RE.subscribe(TiledWriter(client))
    result = run(RE, band_trial(cryostat, HEATING, LIMITS, CANDIDATE)).plan_result
    yield_ = result_from_run(client[result.run_uid])
    again = yield_.score()
    live = result.score()
    assert again.status == "ok" == live.status
    assert [s.target for s in yield_.steps] == [105, 110]
    for a, b in zip(again.steps, live.steps, strict=True):
        assert a.overshoot == pytest.approx(b.overshoot)
        assert a.settling_time == pytest.approx(
            b.settling_time, abs=TIMING.sample_period
        )
    assert yield_.gains == CANDIDATE


@pytest.mark.parametrize("config", [HEATING, COOLING], ids=["heating", "cooling"])
async def test_scores_are_stored_in_tiled(
    RE: RunEngine, cryostat: Cryostat, tiled_client, config
):
    """1.5 K past the first target, in the direction of travel."""
    sign = 1 if config.band.heating else -1
    later: list[tuple[float, float]] = []

    def overshoot(value: float) -> None:
        temp = cryostat.loop_input.temp
        set_mock_value(temp, value + (1.5 * sign if value == 105 else 0))
        if value == 105:
            later.append((time.time() + 0.2, 105.0))

    callback_on_mock_put(cryostat.loop.sp, overshoot)
    set_mock_value(cryostat.loop_input.temp, config.band.start)
    _, client = tiled_client
    RE.subscribe(TiledWriter(client))
    plan = follow(band_trial(cryostat, config, LIMITS, CANDIDATE), cryostat, later)
    result = run(RE, plan).plan_result
    stored = client[result.run_uid]

    steps = stored["step_scores"].read()
    prefix = "cryostat-pid_score-step-"
    assert steps[prefix + "target"].values.tolist() == list(config.band.targets)
    assert steps[prefix + "overshoot"].values == pytest.approx([1.5, 0.0])
    trial = stored["trial_scores"].read()
    prefix = "cryostat-pid_score-trial-"
    assert trial[prefix + "direction"].values.tolist() == [config.band.direction]
    assert trial[prefix + "status"].values.tolist() == ["ok"]
    for key, value in result.score().summary().items():
        assert trial[prefix + key].values == pytest.approx([value]), key
    assert result_from_run(stored).score().steps[0].overshoot == pytest.approx(1.5)


async def test_failed_trial_is_stored_with_its_reason(
    RE: RunEngine, cryostat: Cryostat, tiled_client
):
    callback_on_mock_put(
        cryostat.loop.p,
        lambda v: set_mock_value(cryostat.loop_input.temp, 102.0) if v == 40 else None,
    )
    _, client = tiled_client
    RE.subscribe(TiledWriter(client))
    with pytest.raises(TrialAborted):
        RE(band_trial(cryostat, HEATING, LIMITS, CANDIDATE))
    stored = client.values().first()
    assert "initial_condition" in stored.metadata["stop"]["reason"]
    assert "pre_roll" in stored and "trial_scores" not in stored


STEADY = replace(HEATING, timing=replace(TIMING, start_tolerance=0.2, start_dwell=0.2))


async def test_gains_under_test_wait_for_a_steady_start(
    RE: RunEngine, cryostat: Cryostat
):
    """The return stops 0.4 K off (inside `tolerance`) and recovers later."""
    temp = cryostat.loop_input.temp
    later: list[tuple[float, float]] = []

    def arrive_low(value: float) -> None:
        set_mock_value(temp, value - (0.4 if value == 100 else 0))
        if value == 100:
            later.append((time.time() + 0.6, 100.0))

    callback_on_mock_put(cryostat.loop.sp, arrive_low)
    plan = follow(band_trial(cryostat, STEADY, LIMITS, CANDIDATE), cryostat, later)
    result = run(RE, plan).plan_result
    assert result.reset_duration >= 0.8
    # Approved gains throughout the recovery; candidate only once it was over.
    assert 40 not in result.samples["reset"]["p"]
    assert set(result.samples["pre_roll"]["temperature"]) == {100.0}


async def test_never_steady_start_is_not_blamed_on_the_gains(
    RE: RunEngine, cryostat: Cryostat
):
    callback_on_mock_put(
        cryostat.loop.sp, lambda v: set_mock_value(cryostat.loop_input.temp, v - 0.4)
    )
    with pytest.raises(TrialAborted, match="not held within 0.2 K") as e:
        RE(band_trial(cryostat, STEADY, LIMITS, CANDIDATE))
    assert e.value.kind == "reset"
    assert CANDIDATE.as_tuple() not in gain_writes(cryostat)


async def test_moves_outside_trial_still_use_schedule(
    RE: RunEngine, cryostat: Cryostat
):
    RE(band_trial(cryostat, HEATING, LIMITS, CANDIDATE))
    RE(bps.mv(cryostat, 200))
    assert gain_writes(cryostat)[-1] == cryostat.scheduled_pids(200, True)
