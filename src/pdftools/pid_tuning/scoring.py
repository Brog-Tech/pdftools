"""Score how well a set of gains tracked a band. Pure functions, numpy only.

Definitions (all per step, then aggregated over the band):

Time reference
    Each step's clock starts at ``t_start``, the moment its setpoint was
    written, and the step is observed until ``t_end``. Only samples in
    ``[t_start, t_end)`` count toward that step, so a sample at the boundary
    belongs to the next step.

Reference trajectory
    ``r(t)`` ramps from the previous target to the new target at the trial's
    ramp rate, starting at ``t_start``, then stays at the target. With no ramp
    rate it is the target from ``t_start``. It is computed here from the
    configuration, not read back from the controller.

Overshoot (K, >= 0)
    How far the temperature went past the target in the direction of travel:
    ``max(T) - target`` when heating, ``target - min(T)`` when cooling, or 0.

Settling time (s from ``t_start``)
    The time of the first sample after which every sample to the end of the
    window is within ``tolerance`` of the target, provided that stretch lasts
    at least ``dwell`` seconds. Otherwise the step is *unsettled*: its
    settling time is NaN and its censored settling time is the window length.

IAE (K s)
    Trapezoidal integral of ``|T - r(t)|`` over the step's valid samples.

Steady state
    Over the last ``steady_window`` seconds of the window: the signed offset
    ``mean(T) - target``, the population standard deviation and the
    peak-to-peak.

Validity
    A step is *invalid* (no metrics) if it has fewer than two finite samples,
    a gap between valid samples (or to either end of the window) longer than
    ``max_gap``, or fewer than two samples in the steady window. Invalid and
    unsettled are reported separately; neither counts as settled.

Aggregation keeps both the mean and the worst step for every metric, so one
bad step cannot disappear in an average.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from pdftools.pid_tuning.config import TrialTiming

# Per-step metrics that are aggregated across a band. For each, "worst" is the
# largest value (largest absolute value for the signed steady-state offset).
STEP_METRICS = (
    "overshoot",
    "settling_time",
    "iae",
    "mean_abs_error",
    "steady_offset",
    "steady_std",
    "steady_p2p",
)

# Separate objectives exposed to the optimizer (all minimized).
DEFAULT_OBJECTIVES = (
    "overshoot_worst",
    "settling_time_worst",
    "iae_total",
    "steady_offset_worst",
    "steady_std_worst",
)


@dataclass(frozen=True)
class StepWindow:
    """When one step ran and what it aimed for.

    Parameters
    ----------
    index
        Position of the step in the band, from 0.
    previous_target, target
        Where the setpoint moved from and to, in K.
    t_start, t_end
        Setpoint write time and end of observation, in seconds on the same
        clock as the samples (epoch seconds for real data).
    ramp_rate
        Setpoint ramp rate in K/min for the reference trajectory, or None for
        an immediate step.
    """

    index: int
    previous_target: float
    target: float
    t_start: float
    t_end: float
    ramp_rate: float | None = None

    @property
    def heating(self) -> bool:
        return self.target > self.previous_target

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start

    def reference(self, t: ArrayLike) -> np.ndarray:
        """The ideal setpoint trajectory at times `t`."""
        t = np.asarray(t, dtype=float)
        if not self.ramp_rate or self.ramp_rate <= 0:
            return np.full_like(t, self.target)
        delta = self.target - self.previous_target
        ramped = self.previous_target + math.copysign(
            self.ramp_rate / 60.0, delta
        ) * np.clip(t - self.t_start, 0.0, None)
        return (
            np.minimum(ramped, self.target)
            if delta > 0
            else np.maximum(ramped, self.target)
        )


@dataclass(frozen=True)
class ScoreSpec:
    """Thresholds used to score steps. See the module docstring."""

    tolerance: float
    dwell: float
    steady_window: float
    max_gap: float

    @classmethod
    def from_timing(cls, timing: TrialTiming) -> "ScoreSpec":
        return cls(
            tolerance=timing.tolerance,
            dwell=timing.dwell,
            steady_window=timing.steady_window,
            max_gap=timing.max_gap,
        )


@dataclass(frozen=True)
class StepMetrics:
    """Metrics for one step. Numeric fields are NaN when `valid` is False."""

    index: int
    previous_target: float
    target: float
    heating: bool
    window: float
    valid: bool
    problem: str | None
    n_samples: int
    max_gap: float
    settled: bool
    settling_time: float
    settling_time_censored: float
    overshoot: float
    overshoot_fraction: float
    iae: float
    mean_abs_error: float
    steady_offset: float
    steady_std: float
    steady_p2p: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrialMetrics:
    """All steps of one trial and their aggregate.

    `status` is ``"invalid"`` if any step is invalid or a trial-level problem
    was found (e.g. gains changed), else ``"unsettled"`` if any step did not
    settle, else ``"ok"``.
    """

    steps: tuple[StepMetrics, ...]
    problems: tuple[str, ...] = ()

    @property
    def n_invalid(self) -> int:
        return sum(not s.valid for s in self.steps)

    @property
    def n_unsettled(self) -> int:
        return sum(s.valid and not s.settled for s in self.steps)

    @property
    def status(self) -> Literal["ok", "unsettled", "invalid"]:
        if self.problems or self.n_invalid or not self.steps:
            return "invalid"
        if self.n_unsettled:
            return "unsettled"
        return "ok"

    def summary(self) -> dict[str, float]:
        """Mean, worst value and worst step index of each metric.

        Settling time uses the censored value, so an unsettled step counts
        as the full window rather than being dropped. Values are NaN if any
        step is invalid.
        """
        out: dict[str, float] = {
            "n_steps": float(len(self.steps)),
            "n_unsettled": float(self.n_unsettled),
            "n_invalid": float(self.n_invalid),
        }
        valid = self.status != "invalid"
        for name in STEP_METRICS:
            attr = "settling_time_censored" if name == "settling_time" else name
            values = np.array([getattr(s, attr) for s in self.steps], dtype=float)
            if not valid or values.size == 0:
                out[f"{name}_mean"] = out[f"{name}_worst"] = math.nan
                out[f"{name}_worst_step"] = math.nan
                continue
            key = np.abs(values) if name == "steady_offset" else values
            worst = int(np.argmax(key))
            out[f"{name}_mean"] = float(np.mean(key))
            out[f"{name}_worst"] = float(key[worst])
            out[f"{name}_worst_step"] = float(worst)
        out["iae_total"] = (
            float(sum(s.iae for s in self.steps)) if valid and self.steps else math.nan
        )
        return out

    def outcomes(self, names: Sequence[str] = DEFAULT_OBJECTIVES) -> dict[str, float]:
        summary = self.summary()
        return {name: summary[name] for name in names}


def _invalid(step: StepWindow, problem: str, n: int, max_gap: float) -> StepMetrics:
    nan = math.nan
    return StepMetrics(
        index=step.index,
        previous_target=step.previous_target,
        target=step.target,
        heating=step.heating,
        window=step.duration,
        valid=False,
        problem=problem,
        n_samples=n,
        max_gap=max_gap,
        settled=False,
        settling_time=nan,
        settling_time_censored=nan,
        overshoot=nan,
        overshoot_fraction=nan,
        iae=nan,
        mean_abs_error=nan,
        steady_offset=nan,
        steady_std=nan,
        steady_p2p=nan,
    )


def score_step(
    t: ArrayLike, temperature: ArrayLike, step: StepWindow, spec: ScoreSpec
) -> StepMetrics:
    """Score one step from samples ``(t, temperature)``.

    `t` and `temperature` may cover the whole trial; only samples inside the
    step's window are used. Non-finite temperatures count as missing.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(temperature, dtype=float)
    if t.shape != y.shape:
        raise ValueError("t and temperature must have the same shape")
    in_window = (t >= step.t_start) & (t < step.t_end)
    keep = in_window & np.isfinite(y) & np.isfinite(t)
    tv, yv = t[keep], y[keep]
    order = np.argsort(tv, kind="stable")
    tv, yv = tv[order], yv[order]
    n = int(tv.size)
    if n < 2:
        return _invalid(step, "fewer than two valid samples", n, math.inf)
    gaps = np.diff(np.concatenate(([step.t_start], tv, [step.t_end])))
    max_gap = float(gaps.max())
    if max_gap > spec.max_gap:
        return _invalid(
            step, f"{max_gap:.1f} s gap in data (limit {spec.max_gap:g} s)", n, max_gap
        )
    steady = tv >= step.t_end - spec.steady_window
    if int(steady.sum()) < 2:
        return _invalid(step, "fewer than two samples in steady window", n, max_gap)

    target = step.target
    in_tol = np.abs(yv - target) <= spec.tolerance
    settled = False
    settling_time = math.nan
    if in_tol[-1]:
        out_of_tol = np.flatnonzero(~in_tol)
        first_ok = int(out_of_tol[-1]) + 1 if out_of_tol.size else 0
        t_settle = float(tv[first_ok])
        if tv[-1] - t_settle >= spec.dwell:
            settled = True
            settling_time = t_settle - step.t_start

    if step.heating:
        overshoot = max(0.0, float(yv.max()) - target)
    else:
        overshoot = max(0.0, target - float(yv.min()))
    size = abs(target - step.previous_target)

    error = np.abs(yv - step.reference(tv))
    iae = float(np.trapezoid(error, tv))
    span = float(tv[-1] - tv[0])

    ys = yv[steady]
    return StepMetrics(
        index=step.index,
        previous_target=step.previous_target,
        target=target,
        heating=step.heating,
        window=step.duration,
        valid=True,
        problem=None,
        n_samples=n,
        max_gap=max_gap,
        settled=settled,
        settling_time=settling_time,
        settling_time_censored=settling_time if settled else step.duration,
        overshoot=overshoot,
        overshoot_fraction=overshoot / size if size else math.nan,
        iae=iae,
        mean_abs_error=iae / span if span > 0 else math.nan,
        steady_offset=float(ys.mean() - target),
        steady_std=float(ys.std()),
        steady_p2p=float(ys.max() - ys.min()),
    )


def score_trial(
    t: ArrayLike,
    temperature: ArrayLike,
    steps: Sequence[StepWindow],
    spec: ScoreSpec,
    *,
    problems: Sequence[str] = (),
) -> TrialMetrics:
    """Score every step of a trial. `problems` marks the whole trial invalid."""
    return TrialMetrics(
        steps=tuple(score_step(t, temperature, s, spec) for s in steps),
        problems=tuple(problems),
    )


def pareto_front(
    points: Sequence[Mapping[str, float]], objectives: Sequence[str]
) -> list[int]:
    """Indices of the points no other point beats on every objective.

    All objectives are minimized. Points with a missing or non-finite value
    in any objective are left out.
    """
    usable = [
        i
        for i, p in enumerate(points)
        if all(math.isfinite(float(p.get(o, math.nan))) for o in objectives)
    ]
    values = {i: np.array([float(points[i][o]) for o in objectives]) for i in usable}
    front = []
    for i in usable:
        dominated = any(
            np.all(values[j] <= values[i]) and np.any(values[j] < values[i])
            for j in usable
            if j != i
        )
        if not dominated:
            front.append(i)
    return front
