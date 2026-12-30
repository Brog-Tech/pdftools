"""Run one set of gains over a whole band on the real cryostat.

`band_trial` is an ordinary bluesky plan and writes only through bluesky
messages. One trial is one run:

1. Before the run: check the band, gains and limits (pure, nothing written),
   then read the heater and sensor setup and refuse to start if it is not
   within the approved limits or differs from `expected_conditions`.
2. ``reset`` stream: with the approved schedule gains, return to
   ``band.start`` and wait until settled (at most ``reset_timeout``). With
   ``start_dwell`` set, also wait there until the approved gains have held it
   within ``start_tolerance`` for that long.
3. ``pre_roll`` stream: write the candidate gains (gain scheduling off) and
   hold at ``band.start`` for ``pre_roll`` seconds. The last ``dwell``
   seconds must be within ``tolerance`` or the trial is aborted.
4. ``primary`` stream: for each target, write the setpoint through the
   `Cryostat` move (limits, settle check) and sample for a fixed window of
   ramp time plus ``settle_window`` seconds.
5. ``step_scores`` stream (one event per step) and ``trial_scores`` stream (one
   event): the metrics of `pdftools.pid_tuning.scoring`, so a stored run holds
   its own result. An aborted trial has none; its stop document says why.
6. Cleanup, always: restore the ramp rate and move settings, write the
   approved schedule gains for where the setpoint now is, and switch gain
   scheduling back on. After a failure or abort the setpoint is sent back to
   ``band.start`` (and the heater turned off if ``on_abort="heater_off"``).

Every sample is checked as it arrives; the trial is aborted (`TrialAborted`)
if the temperature leaves the approved range, passes the target by more than
``overshoot_abort``, the temperature reading is missing for longer than
``max_gap``, or the trial runs past ``max_trial_duration``.

Times in the result are this computer's clock (``time.time()``), taken when
each reading arrives; each step's clock starts just before its setpoint is
written.
"""

import math
import time
import uuid
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import bluesky.plan_stubs as bps
import bluesky.preprocessors as bpp
import numpy as np
from bluesky.utils import FailedPause, MsgGenerator, RequestAbort
from ophyd_async.core import SignalR, StandardReadable, soft_signal_rw
from ophyd_async.plan_stubs import ensure_connected

from pdftools.lakeshore import (
    Cryostat,
    Lakeshore336LoopMode,
    Lakeshore336RangeSelect,
    Lakeshore336Switch,
)
from pdftools.pid_tuning.config import (
    GAIN_READBACK_TOL,
    Gains,
    OperatorLimits,
    TrialConfig,
    check_gains,
    check_trial,
)
from pdftools.pid_tuning.scoring import (
    STEP_METRICS,
    ScoreSpec,
    StepWindow,
    TrialMetrics,
    score_trial,
)

PLAN_NAME = "pid_band_trial"
RUN_KEY = "pid_band_trial"
SAMPLE_KEYS = (
    "temperature",
    "setpoint",
    "setpoint_rbv",
    "p",
    "i",
    "d",
    "output",
    "ramp",
    "phase",
    "step_index",
    "step_target",
    "step_start",
)
AbortKind = Literal[
    "safety",
    "data",
    "duration",
    "reset",
    "initial_condition",
    "conditions",
    "gains",
    "stopped",
]


class TrialAborted(RuntimeError):
    """A trial was stopped by its own checks. `kind` says which."""

    def __init__(self, kind: AbortKind, reason: str) -> None:
        super().__init__(f"PID trial aborted ({kind}): {reason}")
        self.kind = kind
        self.reason = reason


class TrialProgress(StandardReadable):
    """Soft signals that label every sample with where the trial was.

    Read alongside the temperatures, so each event records its phase,
    step index, step target and the time its setpoint was written. Nothing
    here touches hardware.
    """

    def __init__(self, name: str = "") -> None:
        with self.add_children_as_readables():
            self.phase = soft_signal_rw(str, initial_value="idle")
            self.step_index = soft_signal_rw(int, initial_value=-1)
            self.step_target = soft_signal_rw(float, initial_value=math.nan)
            self.step_start = soft_signal_rw(float, initial_value=math.nan)
        super().__init__(name=name)


# Per-step values saved in the "step_scores" stream (see `StepMetrics`).
STEP_SCORES: dict[str, type] = {
    "index": int,
    "previous_target": float,
    "target": float,
    "valid": bool,
    "settled": bool,
    "settling_time": float,
    "settling_time_censored": float,
    "overshoot": float,
    "overshoot_fraction": float,
    "iae": float,
    "mean_abs_error": float,
    "steady_offset": float,
    "steady_std": float,
    "steady_p2p": float,
}
# Values saved in the "trial_scores" stream (see `TrialMetrics.summary`).
TRIAL_SCORES: dict[str, type] = {
    "status": str,
    "problems": str,
    **dict.fromkeys(("n_steps", "n_unsettled", "n_invalid"), float),
    **{f"{m}_{a}": float for m in STEP_METRICS for a in ("mean", "worst")},
    **{f"{m}_worst_step": float for m in STEP_METRICS},
    "iae_total": float,
}


class ScoreTable(StandardReadable):
    """Soft signals that put one row of scores into a stream."""

    def __init__(self, columns: Mapping[str, type], name: str = "") -> None:
        self._columns = tuple(columns)
        with self.add_children_as_readables():
            self.direction = soft_signal_rw(str, initial_value="")
            for key, datatype in columns.items():
                setattr(self, key, soft_signal_rw(datatype))
        super().__init__(name=name)

    def save(
        self, stream: str, direction: str, values: Mapping[str, Any]
    ) -> MsgGenerator[None]:
        args: list[Any] = [self.direction, direction]
        for key in self._columns:
            args += [getattr(self, key), values[key]]
        yield from bps.mv(*args)
        yield from bps.trigger_and_read([self], name=stream)


class TrialScores:
    """The two score tables of a trial, reusable from one trial to the next."""

    def __init__(self, name: str) -> None:
        self.steps = ScoreTable(STEP_SCORES, name=f"{name}-step")
        self.trial = ScoreTable(TRIAL_SCORES, name=f"{name}-trial")

    def save(self, metrics: TrialMetrics, direction: str) -> MsgGenerator[None]:
        yield from ensure_connected(self.steps, self.trial)
        for step in metrics.steps:
            yield from self.steps.save("step_scores", direction, step.to_dict())
        problems = [*metrics.problems]
        problems += [f"step {s.index}: {s.problem}" for s in metrics.steps if s.problem]
        yield from self.trial.save(
            "trial_scores",
            direction,
            {
                "status": metrics.status,
                "problems": "; ".join(problems),
                **metrics.summary(),
            },
        )


@dataclass(repr=False)
class TrialResult:
    """Everything recorded about one trial, tied to its bluesky run.

    `gains` is None for a baseline trial run with the approved schedule;
    `expected_gains` then holds what the schedule should have used per step.
    `samples` maps stream name to ``{key: array}`` with keys `SAMPLE_KEYS`
    plus ``"time"``.
    """

    trial_id: str
    run_uid: str
    suggestion_id: Hashable | None
    gains: Gains | None
    expected_gains: tuple[Gains, ...]
    config: TrialConfig
    conditions: dict[str, Any]
    reset_duration: float
    steps: tuple[StepWindow, ...]
    samples: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    end_conditions: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"TrialResult(trial_id={self.trial_id!r}, run_uid={self.run_uid!r}, "
            f"suggestion_id={self.suggestion_id!r}, gains={self.gains})"
        )

    @property
    def gain_mode(self) -> Literal["candidate", "schedule"]:
        return "schedule" if self.gains is None else "candidate"

    def problems(self) -> list[str]:
        """Trial-level reasons the data cannot be trusted.

        Flags gains that differ from what the trial meant to run and heater or
        sensor setup that changed during the trial. When the schedule changes
        gains at a step, the readbacks may show the previous gains for up to
        ``timing.gain_settle`` seconds; any other value is flagged at once, and
        so are gains that never arrive.
        """
        out = []
        primary = self.samples.get("primary", {})
        t = primary.get("time", np.array([]))
        timing = self.config.timing
        previous = _last_gains(self.samples.get("pre_roll", {}))
        for step, expected in zip(self.steps, self.expected_gains, strict=True):
            sel = (t >= step.t_start + timing.sample_period) & (t <= step.t_end)
            rows = np.column_stack([primary[k][sel] for k in ("p", "i", "d")])
            for n, (when, row) in enumerate(zip(t[sel], rows, strict=True)):
                if expected.isclose(*row, abs_tol=GAIN_READBACK_TOL):
                    continue
                elapsed = when - step.t_start
                # P, I and D are polled separately, so each may lag by itself.
                catching_up = (
                    previous is not None
                    and elapsed <= timing.gain_settle
                    and n < len(rows) - 1
                    and all(
                        min(abs(v - old), abs(v - new)) <= GAIN_READBACK_TOL
                        for v, old, new in zip(
                            row, previous, expected.as_tuple(), strict=True
                        )
                    )
                )
                if not catching_up:
                    p, i, d = row
                    out.append(
                        f"step {step.index}: gains read ({p:g}, {i:g}, {d:g}) "
                        f"{elapsed:.1f} s into the step, "
                        f"expected {expected.as_tuple()}"
                    )
                    break
            previous = expected.as_tuple()
        changed = {
            k: (v, self.end_conditions.get(k))
            for k, v in self.conditions.items()
            if self.end_conditions and self.end_conditions.get(k) != v
        }
        if changed:
            out.append(f"setup changed during trial: {changed}")
        return out

    def score(self, spec: ScoreSpec | None = None) -> TrialMetrics:
        primary = self.samples["primary"]
        return score_trial(
            primary["time"],
            primary["temperature"],
            self.steps,
            spec or ScoreSpec.from_timing(self.config.timing),
            problems=self.problems(),
        )


def _last_gains(samples: Mapping[str, np.ndarray]) -> tuple[float, ...] | None:
    """The last (P, I, D) read in a stream, or None if it has no samples."""
    if not len(samples.get("time", ())):
        return None
    return tuple(float(samples[k][-1]) for k in ("p", "i", "d"))


def _plain(value: Any) -> Any:
    """Enums to their string value, for metadata and comparisons."""
    return getattr(value, "value", value)


def read_conditions(cryostat: Cryostat) -> MsgGenerator[dict[str, Any]]:
    """Read the heater and sensor setup that must stay the same across trials."""
    loop = cryostat.loop
    out = {}
    for key, sig in (
        ("input", loop.loop_in_rb),
        ("loop_mode", loop.loop_mode),
        ("loop_enabled", loop.enbl),
        ("ramp_enabled", loop.ramp_enbl),
        ("heater_range", loop.range),
        ("heater_max_current", loop.maxi),
        ("heater_resistance", loop.resistance),
    ):
        out[key] = _plain((yield from bps.rd(sig)))
    return out


def condition_problems(
    conditions: Mapping[str, Any],
    cryostat: Cryostat,
    limits: OperatorLimits,
    expected: Mapping[str, Any] | None = None,
) -> list[str]:
    """Why `conditions` (from `read_conditions`) are not fit for a trial."""
    out = []
    channel = _plain(cryostat.loop_input.channel)
    if conditions["input"] != channel:
        out.append(f"loop uses input {conditions['input']}, cryostat reads {channel}")
    if conditions["loop_mode"] != Lakeshore336LoopMode.PID.value:
        out.append(f"loop mode is {conditions['loop_mode']}, not PID")
    if conditions["loop_enabled"] != Lakeshore336Switch.ON.value:
        out.append("loop is not enabled")
    if conditions["ramp_enabled"] != Lakeshore336Switch.ON.value:
        out.append("setpoint ramping is not enabled")
    allowed = sorted(r.value for r in limits.heater_ranges)
    if conditions["heater_range"] not in allowed:
        out.append(f"heater range {conditions['heater_range']} not in {allowed}")
    if conditions["heater_max_current"] > limits.max_heater_current:
        out.append(
            f"heater max current {conditions['heater_max_current']} A exceeds "
            f"{limits.max_heater_current} A"
        )
    for key, value in (expected or {}).items():
        if conditions.get(key) != value:
            out.append(
                f"{key} is {conditions.get(key)!r}, earlier trials used {value!r}"
            )
    return out


def safety_problem(
    temperature: float,
    target: float | None,
    heating: bool | None,
    limits: OperatorLimits,
) -> str | None:
    """Why a temperature reading must stop the trial, or None.

    "Past the target" means above it when heating and below it when cooling;
    `heating` None (holding still) counts both. `target` None checks only the
    absolute range (used while resetting). Non-finite readings are handled by
    the missing-data check instead.
    """
    if not math.isfinite(temperature):
        return None
    if not limits.min_temp <= temperature <= limits.max_temp:
        return (
            f"temperature {temperature:.3f} K outside the approved "
            f"[{limits.min_temp:g}, {limits.max_temp:g}] K"
        )
    if target is None:
        return None
    past = temperature - target if heating else target - temperature
    if heating is None:
        past = abs(temperature - target)
    if past > limits.overshoot_abort:
        return (
            f"temperature {temperature:.3f} K is {past:.3f} K past target "
            f"{target:g} K (limit {limits.overshoot_abort:g} K)"
        )
    return None


@dataclass
class _Recorder:
    """Takes samples into named streams and runs the live checks."""

    readables: list[Any]
    keys: dict[str, SignalR]
    limits: OperatorLimits
    max_gap: float
    deadline: float
    stop_requested: Callable[[], bool] | None = None
    rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    last_valid: float = field(default_factory=time.time)

    def sample(
        self, stream: str, target: float | None, heating: bool | None
    ) -> MsgGenerator[dict[str, Any]]:
        reading = yield from bps.trigger_and_read(self.readables, name=stream)
        now = time.time()
        row: dict[str, Any] = {"time": now}
        for key, sig in self.keys.items():
            row[key] = _plain(reading[sig.name]["value"])
        self.rows.setdefault(stream, []).append(row)

        temp = float(row["temperature"])
        if math.isfinite(temp):
            self.last_valid = now
        elif now - self.last_valid > self.max_gap:
            raise TrialAborted("data", f"no valid temperature for {self.max_gap:g} s")
        problem = safety_problem(temp, target, heating, self.limits)
        if problem:
            raise TrialAborted("safety", problem)
        if self.stop_requested is not None and self.stop_requested():
            raise TrialAborted("stopped", "stop requested")
        if now > self.deadline:
            raise TrialAborted("duration", "trial ran past max_trial_duration")
        return row

    def until(
        self,
        stream: str,
        period: float,
        end: float | None,
        status: Any | None = None,
        target: float | None = None,
        heating: bool | None = None,
    ) -> MsgGenerator[None]:
        """Sample every `period` until `end` has passed and `status` is done."""
        start = time.time()
        n = 0
        while True:
            yield from self.sample(stream, target, heating)
            now = time.time()
            if (end is None or now >= end) and (status is None or status.done):
                return
            n += 1
            yield from bps.sleep(max(0.0, start + n * period - time.time()))

    def until_steady(
        self,
        stream: str,
        period: float,
        target: float,
        tolerance: float,
        dwell: float,
        deadline: float,
    ) -> MsgGenerator[None]:
        """Sample until `dwell` s in a row are within `tolerance` of `target`."""
        since = None
        while True:
            row = yield from self.sample(stream, None, None)
            if abs(row["temperature"] - target) <= tolerance:  # False for NaN
                since = row["time"] if since is None else since
                if row["time"] - since >= dwell:
                    return
            else:
                since = None
            if row["time"] >= deadline:
                raise TrialAborted(
                    "reset",
                    f"not held within {tolerance:g} K of {target:g} K for "
                    f"{dwell:g} s before the timeout (now {row['temperature']:.3f} K)",
                )
            yield from bps.sleep(period)

    def arrays(self) -> dict[str, dict[str, np.ndarray]]:
        out = {}
        for stream, rows in self.rows.items():
            cols: dict[str, np.ndarray] = {}
            for key in ("time", *SAMPLE_KEYS):
                values = [r[key] for r in rows]
                cols[key] = np.asarray(
                    values, dtype=object if key == "phase" else float
                )
            out[stream] = cols
        return out


def band_trial(
    cryostat: Cryostat,
    config: TrialConfig,
    limits: OperatorLimits,
    gains: Gains | None,
    *,
    trial_id: str | None = None,
    suggestion_id: Hashable | None = None,
    expected_conditions: Mapping[str, Any] | None = None,
    progress: TrialProgress | None = None,
    scores: TrialScores | None = None,
    md: Mapping[str, Any] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> MsgGenerator[TrialResult]:
    """Run `gains` over the whole band of `config` as one bluesky run.

    Pass ``gains=None`` for a baseline trial that uses the cryostat's own
    approved PID schedule, exactly as a normal move would.

    Returns a `TrialResult` holding the run uid, the samples and the step
    windows; score it with ``result.score()``. Raises `TrialAborted` (after
    cleanup) if a live check fails, and ``ValueError`` before touching
    anything if the band, gains or limits do not agree.

    `stop_requested` is asked at every sample; once it returns True the trial
    is aborted with the usual cleanup.

    See the module docstring for the sequence and the cleanup.
    """
    band, timing = config.band, config.timing
    check_trial(
        config,
        limits,
        cryostat_min_temp=cryostat.min_temp,
        cryostat_max_temp=cryostat.max_temp,
    )
    if gains is not None:
        check_gains(gains, limits)
    for name, (p, i, d) in _schedule_used(cryostat, config).items():
        try:
            check_gains(Gains(p, i, d), limits)
        except ValueError as e:
            raise ValueError(
                f"Approved schedule gains for {name} are outside the operator "
                f"limits, so they cannot be used for reset/cleanup: {e}"
            ) from e

    loop = cryostat.loop
    progress = progress or TrialProgress(name=f"{cryostat.name}-pid_trial")
    scores = scores or TrialScores(name=f"{cryostat.name}-pid_score")
    trial_id = trial_id or uuid.uuid4().hex[:12]
    keys: dict[str, SignalR] = {
        "temperature": cryostat.loop_input.temp,
        "setpoint": loop.sp,
        "setpoint_rbv": loop.sprdk,
        "p": loop.p,
        "i": loop.i,
        "d": loop.d,
        "output": loop.output,
        "ramp": loop.ramp,
        "phase": progress.phase,
        "step_index": progress.step_index,
        "step_target": progress.step_target,
        "step_start": progress.step_start,
    }
    targets = band.targets
    previous = (band.start, *targets[:-1])
    if gains is None:
        expected = tuple(
            _baseline_gains(cryostat, config, prev, tgt)
            for prev, tgt in zip(previous, targets, strict=True)
        )
    else:
        expected = tuple(gains for _ in targets)

    state: dict[str, Any] = {"aborted": False, "gains_written": False}
    recorder_box: list[_Recorder] = []

    def setup() -> MsgGenerator[dict[str, Any]]:
        yield from ensure_connected(progress)
        conditions = yield from read_conditions(cryostat)
        problems = condition_problems(conditions, cryostat, limits, expected_conditions)
        if problems:
            raise TrialAborted("conditions", "; ".join(problems))
        state["saved"] = {
            "ramp": (yield from bps.rd(loop.ramp)),
            "tolerance": (yield from bps.rd(loop.tolerance)),
            "settle_time": (yield from bps.rd(loop.settle_time)),
            "error_on_move_timeout": (yield from bps.rd(loop.error_on_move_timeout)),
            "auto_pid": (yield from bps.rd(cryostat.auto_pid)),
        }
        return conditions

    def write_gains(g: Gains) -> MsgGenerator[None]:
        state["gains_written"] = True
        yield from bps.mv(loop.p, g.p, loop.i, g.i, loop.d, g.d)
        # The readbacks are polled and lag the write: wait for them to agree.
        deadline = time.time() + timing.gain_settle
        while True:
            read = []
            for sig in (loop.p, loop.i, loop.d):
                read.append((yield from bps.rd(sig)))
            if g.isclose(*read, abs_tol=GAIN_READBACK_TOL):
                return
            if time.time() >= deadline:
                raise TrialAborted(
                    "gains",
                    f"controller reads {read} {timing.gain_settle:g} s after "
                    f"writing {g.as_tuple()}",
                )
            yield from bps.sleep(min(0.5, timing.sample_period))

    def run_body(conditions: dict[str, Any]) -> MsgGenerator[TrialResult]:
        start_time = time.time()
        rec = _Recorder(
            readables=[*keys.values()],
            keys=keys,
            limits=limits,
            max_gap=timing.max_gap,
            deadline=start_time + limits.max_trial_duration,
            stop_requested=stop_requested,
        )
        recorder_box.append(rec)
        uid = yield from bps.open_run(
            _run_md(cryostat, config, limits, gains, trial_id, suggestion_id, keys)
            | dict(md or {})
        )

        def inner() -> MsgGenerator[TrialResult]:
            # Trial-wide settings; restored by cleanup.
            yield from bps.mv(
                cryostat.auto_pid,
                False,
                loop.ramp,
                band.ramp_rate,
                loop.tolerance,
                timing.tolerance,
                loop.settle_time,
                timing.dwell,
                loop.error_on_move_timeout,
                False,
            )

            # 2. Reset to start with approved gains.
            yield from bps.mv(progress.phase, "reset", progress.step_index, -1)
            temp_now = yield from bps.rd(cryostat.loop_input.temp)
            reset_heating = band.start > temp_now
            yield from write_gains(
                Gains(*cryostat.scheduled_pids(band.start, reset_heating))
            )
            t_reset = time.time()
            status = yield from bps.abs_set(
                cryostat, band.start, group="pid_reset", timeout=timing.reset_timeout
            )
            yield from rec.until(
                "reset", timing.sample_period, None, status=status, target=None
            )
            yield from bps.wait(group="pid_reset")
            if timing.start_dwell > 0:
                # The move gives up after a time based on its distance, which is
                # short when already near `start`: judge arrival here instead.
                yield from rec.until_steady(
                    "reset",
                    timing.sample_period,
                    band.start,
                    timing.start_tolerance,
                    timing.start_dwell,
                    t_reset + timing.reset_timeout,
                )
            reset_duration = time.time() - t_reset
            reached = rec.rows["reset"][-1]["temperature"]
            if not abs(reached - band.start) <= timing.tolerance:
                raise TrialAborted(
                    "reset",
                    f"reached {reached:.3f} K, not within {timing.tolerance:g} K of "
                    f"{band.start:g} K after {reset_duration:.0f} s",
                )

            # 3. Pre-roll at start with the gains under test.
            if gains is not None:
                yield from write_gains(gains)
            yield from bps.mv(
                progress.phase,
                "pre_roll",
                progress.step_target,
                band.start,
                progress.step_start,
                time.time(),
            )
            t_pre = time.time()
            yield from rec.until(
                "pre_roll",
                timing.sample_period,
                t_pre + timing.pre_roll,
                target=band.start,
                heating=None,
            )
            _check_pre_roll(rec.rows["pre_roll"], band.start, timing)

            # 4. The band.
            if gains is None:
                yield from bps.mv(cryostat.auto_pid, True)
            steps = []
            for k, (prev, target) in enumerate(zip(previous, targets, strict=True)):
                window = config.step_window(target - prev)
                t0 = time.time()
                yield from bps.mv(
                    progress.phase,
                    "step",
                    progress.step_index,
                    k,
                    progress.step_target,
                    target,
                    progress.step_start,
                    t0,
                )
                status = yield from bps.abs_set(
                    cryostat, target, group=f"pid_step_{k}", timeout=window
                )
                yield from rec.until(
                    "primary",
                    timing.sample_period,
                    t0 + window,
                    status=status,
                    target=target,
                    heating=band.heating,
                )
                yield from bps.wait(group=f"pid_step_{k}")
                steps.append(
                    StepWindow(k, prev, target, t0, t0 + window, band.ramp_rate)
                )

            end_conditions = yield from read_conditions(cryostat)
            result = TrialResult(
                trial_id=trial_id,
                run_uid=uid,
                suggestion_id=suggestion_id,
                gains=gains,
                expected_gains=expected,
                config=config,
                conditions=conditions,
                reset_duration=reset_duration,
                steps=tuple(steps),
                samples=rec.arrays(),
                end_conditions=end_conditions,
            )
            yield from scores.save(result.score(), band.direction)
            return result

        def close_failed(e: Exception) -> MsgGenerator[None]:
            status = "abort" if isinstance(e, RequestAbort | GeneratorExit) else "fail"
            yield from bps.close_run(exit_status=status, reason=repr(e))

        def close_ok() -> MsgGenerator[None]:
            yield from bps.close_run()

        return (
            yield from bpp.contingency_wrapper(
                inner(), except_plan=close_failed, else_plan=close_ok
            )
        )

    def trial() -> MsgGenerator[TrialResult]:
        conditions = yield from setup()
        # Own run key, so the trial can run inside an optimizer's run.
        return (yield from bpp.set_run_key_wrapper(run_body(conditions), RUN_KEY))

    def mark_aborted(e: Exception) -> MsgGenerator[None]:
        state["aborted"] = True
        yield from bps.null()

    def cleanup() -> MsgGenerator[None]:
        saved = state.get("saved")
        if saved is None:  # failed before anything was written
            return
        yield from bps.mv(loop.ramp, saved["ramp"])
        temp_now = yield from bps.rd(cryostat.loop_input.temp)
        if state["aborted"]:
            final_sp = band.start
        else:
            final_sp = yield from bps.rd(loop.sp)
        if state["gains_written"] or state["aborted"]:
            if abs(final_sp - temp_now) > cryostat.pid_deadband:
                heating = final_sp > temp_now
            else:  # at rest: the table the band just used
                heating = band.heating
            p, i, d = cryostat.scheduled_pids(final_sp, heating)
            yield from bps.mv(loop.p, p, loop.i, i, loop.d, d)
        if state["aborted"]:
            yield from bps.mv(loop.sp, final_sp)
            if config.on_abort == "heater_off":
                yield from bps.mv(loop.range, Lakeshore336RangeSelect.OFF)
        yield from bps.mv(
            loop.tolerance,
            saved["tolerance"],
            loop.settle_time,
            saved["settle_time"],
            loop.error_on_move_timeout,
            saved["error_on_move_timeout"],
            cryostat.auto_pid,
            saved["auto_pid"],
            progress.phase,
            "idle",
            progress.step_index,
            -1,
        )

    def full_cleanup() -> MsgGenerator[None]:
        # An abort that arrives while cleanup is running would cut it short and
        # leave the candidate gains on: finish it as an aborted trial, then let
        # the abort through.
        try:
            yield from cleanup()
        except (RequestAbort, FailedPause):
            state["aborted"] = True
            yield from cleanup()
            raise

    return (
        yield from bpp.contingency_wrapper(
            trial(), except_plan=mark_aborted, final_plan=full_cleanup
        )
    )


def _check_pre_roll(rows: list[dict[str, Any]], start: float, timing: Any) -> None:
    t_end = rows[-1]["time"]
    tail = [r for r in rows if r["time"] >= t_end - timing.dwell]
    bad = [
        r["temperature"]
        for r in tail
        if not (
            math.isfinite(r["temperature"])
            and abs(r["temperature"] - start) <= timing.tolerance
        )
    ]
    if bad or len(tail) < 2:
        raise TrialAborted(
            "initial_condition",
            f"not within {timing.tolerance:g} K of {start:g} K for the last "
            f"{timing.dwell:g} s of pre-roll (readings out: {bad[:5]})",
        )


def _baseline_gains(
    cryostat: Cryostat, config: TrialConfig, previous: float, target: float
) -> Gains:
    """Gains the schedule applies for one step of a baseline trial.

    With a step inside the cryostat's PID deadband the schedule keeps the
    gains it had; the baseline then reports the reset gains for that step.
    """
    if abs(target - previous) > cryostat.pid_deadband:
        return Gains(*cryostat.scheduled_pids(target, config.band.heating))
    return Gains(*cryostat.scheduled_pids(config.band.start, not config.band.heating))


def _schedule_used(cryostat: Cryostat, config: TrialConfig) -> dict[str, tuple]:
    band = config.band
    used = {
        f"reset to {band.start:g} K ({d})": cryostat.scheduled_pids(band.start, h)
        for h, d in ((True, "heating"), (False, "cooling"))
    }
    for target in band.targets:
        used[f"{target:g} K ({band.direction})"] = cryostat.scheduled_pids(
            target, band.heating
        )
    return used


def _run_md(
    cryostat: Cryostat,
    config: TrialConfig,
    limits: OperatorLimits,
    gains: Gains | None,
    trial_id: str,
    suggestion_id: Hashable | None,
    keys: Mapping[str, SignalR],
) -> dict[str, Any]:
    return {
        "plan_name": PLAN_NAME,
        "purpose": "PID tuning trial",
        "pid_tuning": {
            "trial_id": trial_id,
            "suggestion_id": None if suggestion_id is None else str(suggestion_id),
            "gain_mode": "schedule" if gains is None else "candidate",
            "gains": None if gains is None else list(gains.as_tuple()),
            "config": config.to_dict(),
            "limits": limits.to_dict(),
            "cryostat": cryostat.name,
            "heating_pids": _table_md(cryostat.heating_pids),
            "cooling_pids": _table_md(cryostat.cooling_pids),
            "signals": {k: s.name for k, s in keys.items()},
        },
    }


def _table_md(table: Any) -> dict[str, list]:
    thresholds, pids = table
    return {"thresholds": list(thresholds), "pids": [list(p) for p in pids]}


def result_from_run(run: Any, config: TrialConfig | None = None) -> TrialResult:
    """Rebuild a `TrialResult` from a stored run (e.g. a tiled BlueskyRun).

    Uses the start document's ``pid_tuning`` metadata for signal names and
    configuration, and event times (the RunEngine's clock) as sample times,
    so it can re-score runs after the fact.
    """
    from pdftools.pid_tuning.config import BandSpec, TrialTiming

    start = run.metadata["start"]
    meta = start["pid_tuning"]
    if config is None:
        c = meta["config"]
        config = TrialConfig(
            band=BandSpec(**c["band"]),
            timing=TrialTiming(**c["timing"]),
            on_abort=c["on_abort"],
        )
    signals = meta["signals"]
    samples = {}
    for stream in ("reset", "pre_roll", "primary"):
        if stream not in run:
            continue
        ds = run[stream].read()
        cols = {"time": np.asarray(ds["time"], dtype=float)}
        for key, name in signals.items():
            cols[key] = np.asarray(ds[name], dtype=object if key == "phase" else float)
        samples[stream] = cols
    primary = samples["primary"]
    steps = []
    band = config.band
    previous = band.start
    for k, target in enumerate(band.targets):
        sel = primary["step_index"] == k
        if not np.any(sel):
            break
        t0 = float(primary["step_start"][sel][0])
        window = config.step_window(target - previous)
        steps.append(StepWindow(k, previous, target, t0, t0 + window, band.ramp_rate))
        previous = target
    gains = None if meta["gains"] is None else Gains(*meta["gains"])
    expected = tuple(gains for _ in steps) if gains is not None else ()
    if gains is None:
        heating_table = meta["heating_pids"], meta["cooling_pids"]
        expected = tuple(_gains_from_md(heating_table, s, config) for s in steps)
    return TrialResult(
        trial_id=meta["trial_id"],
        run_uid=start["uid"],
        suggestion_id=meta["suggestion_id"],
        gains=gains,
        expected_gains=expected,
        config=config,
        conditions={},
        reset_duration=math.nan,
        steps=tuple(steps),
        samples=samples,
    )


def _gains_from_md(
    tables: tuple[dict, dict], step: StepWindow, config: TrialConfig
) -> Gains:
    from pdftools.lakeshore import lookup_pids

    heating, cooling = tables
    table = heating if config.band.heating else cooling
    return Gains(
        *lookup_pids(
            (table["thresholds"], [tuple(p) for p in table["pids"]]), step.target
        )
    )


__all__: list[str] = [
    "TrialAborted",
    "TrialProgress",
    "TrialResult",
    "TrialScores",
    "band_trial",
    "condition_problems",
    "read_conditions",
    "result_from_run",
    "safety_problem",
]
