"""What a band trial does, and the limits an operator has approved for it.

Nothing here talks to hardware. Units: K, K/min, seconds, amps.

A *band* is one direction of travel through part of the temperature range,
e.g. heating from 100 K to 200 K in +20 K steps at 5 K/min. Each candidate set
of gains is run over the whole band; the band is never split into separately
tuned steps.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

from pdftools.lakeshore import Lakeshore336RangeSelect

# Gain ranges the Lake Shore 336 accepts (Model 336 manual, PID command).
LS336_P_RANGE = (0.1, 1000.0)
LS336_I_RANGE = (0.1, 1000.0)
LS336_D_RANGE = (0.0, 200.0)

# The 336 keeps gains to one decimal place and cuts off the rest (2.97 is
# stored as 2.9), so a readback may be up to one step from the value written.
LS336_GAIN_DECIMALS = 1
GAIN_READBACK_TOL = 0.11

# Relative slack when checking that (stop - start) / step is a whole number.
_STEP_SLACK = 1e-6


def _finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, not {value}")


@dataclass(frozen=True)
class Gains:
    """One set of P, I, D gains as the Lake Shore 336 takes them."""

    p: float
    i: float
    d: float

    def __post_init__(self) -> None:
        for name in ("p", "i", "d"):
            # Always floats: tables often hold ints, and Ax rejects those.
            object.__setattr__(self, name, float(getattr(self, name)))
            _finite(name, getattr(self, name))

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.p, self.i, self.d)

    def rounded(self) -> "Gains":
        """These gains to the one decimal place the controller keeps."""
        return Gains(*(round(v, LS336_GAIN_DECIMALS) for v in self.as_tuple()))

    def isclose(self, p: float, i: float, d: float, abs_tol: float = 1e-3) -> bool:
        """True if (p, i, d) equal these gains to within `abs_tol`.

        The controller stores gains with one decimal place, so readbacks are
        compared with a tolerance rather than exactly.
        """
        return all(
            math.isclose(a, b, rel_tol=0.0, abs_tol=abs_tol)
            for a, b in zip(self.as_tuple(), (p, i, d), strict=True)
        )


@dataclass(frozen=True)
class BandSpec:
    """The temperatures one trial visits.

    The trial starts settled at `start` and then moves to
    ``start + step, start + 2 * step, ..., stop``. The sign of `step` gives the
    direction (positive heats, negative cools) and must agree with
    ``stop - start``. ``stop - start`` must be a whole number of steps.

    Parameters
    ----------
    start, stop
        First (settled) and last temperature of the band, in K.
    step
        Signed step between targets, in K.
    ramp_rate
        Controller setpoint ramp rate during the trial, in K/min. Fixed for
        v1; it is a field rather than a constant so it can become an
        optimized parameter later.
    """

    start: float
    stop: float
    step: float
    ramp_rate: float

    def __post_init__(self) -> None:
        for name in ("start", "stop", "step", "ramp_rate"):
            _finite(name, getattr(self, name))
        if self.step == 0:
            raise ValueError("step must not be 0")
        if self.start == self.stop:
            raise ValueError("start and stop must differ")
        if math.copysign(1, self.step) != math.copysign(1, self.stop - self.start):
            raise ValueError(
                f"step {self.step:+g} K points away from stop: moving from "
                f"{self.start:g} K to {self.stop:g} K needs a "
                f"{'positive' if self.stop > self.start else 'negative'} step"
            )
        if self.ramp_rate <= 0:
            raise ValueError("ramp_rate must be positive")
        n = (self.stop - self.start) / self.step
        if abs(n - round(n)) > _STEP_SLACK * max(1.0, abs(n)):
            raise ValueError(
                f"{self.start:g} K to {self.stop:g} K is not a whole number of "
                f"{self.step:+g} K steps ({n:.3f})"
            )

    @property
    def heating(self) -> bool:
        return self.step > 0

    @property
    def direction(self) -> Literal["heating", "cooling"]:
        return "heating" if self.heating else "cooling"

    @property
    def n_steps(self) -> int:
        return round((self.stop - self.start) / self.step)

    @property
    def targets(self) -> tuple[float, ...]:
        """Targets in the order visited; the last is exactly `stop`."""
        n = self.n_steps
        return tuple(
            self.stop if k == n else self.start + k * self.step for k in range(1, n + 1)
        )

    @property
    def lower(self) -> float:
        return min(self.start, self.stop)

    @property
    def upper(self) -> float:
        return max(self.start, self.stop)

    def reversed(self) -> "BandSpec":
        """The same band travelled the other way."""
        return BandSpec(self.stop, self.start, -self.step, self.ramp_rate)

    def ramp_time(self, delta: float) -> float:
        """Seconds the setpoint takes to ramp through `delta` K."""
        return abs(delta) / self.ramp_rate * 60.0


@dataclass(frozen=True)
class TrialTiming:
    """How long each part of a trial lasts and how arrival is judged.

    Every step gets a fixed window, ``ramp time + settle_window``, whatever the
    gains do, so all candidates are observed for the same time and scored over
    the same horizon. Settling is judged from the data afterwards (see
    `pdftools.pid_tuning.scoring`); the controller's own settle check only
    ends a move early.

    Parameters
    ----------
    tolerance
        Half-width (K) of the band around the target that counts as arrived.
    dwell
        A step has settled once the temperature stays within `tolerance` for
        at least `dwell` seconds and until the end of its window.
    settle_window
        Seconds each step is observed after its setpoint ramp has finished.
    steady_window
        The last `steady_window` seconds of each step give the steady-state
        offset and variability.
    pre_roll
        Seconds held at `start` with the trial's gains before the first step,
        so a gain change at rest has died out. The last `dwell` seconds must
        be within `tolerance` or the trial is aborted.
    reset_timeout
        Longest the return to `start` (with the approved schedule) may take.
    sample_period
        Seconds between samples.
    max_gap
        Longest gap (s) between valid samples before a step is invalid.
        Defaults to three sample periods.
    gain_settle
        Longest (s) the P/I/D readbacks may take to show newly written gains.
        The controller is polled, so they lag the write by a few seconds.
    start_tolerance, start_dwell
        Before the gains under test are written, the approved gains must have
        held the temperature within `start_tolerance` (K, default `tolerance`)
        of `start` for `start_dwell` seconds without a break. Otherwise the
        gains under test inherit a recovery that is not theirs. With
        `start_dwell` 0 the return only has to arrive.
    """

    tolerance: float
    dwell: float
    settle_window: float
    steady_window: float
    pre_roll: float
    reset_timeout: float
    sample_period: float = 1.0
    max_gap: float = field(default=-1.0)
    gain_settle: float = 10.0
    start_tolerance: float = -1.0
    start_dwell: float = 0.0

    def __post_init__(self) -> None:
        for f in fields(self):
            _finite(f.name, getattr(self, f.name))
        if self.max_gap < 0:
            object.__setattr__(self, "max_gap", 3.0 * self.sample_period)
        if self.start_tolerance < 0:
            object.__setattr__(self, "start_tolerance", self.tolerance)
        for name in (
            "tolerance",
            "dwell",
            "settle_window",
            "steady_window",
            "pre_roll",
            "reset_timeout",
            "sample_period",
            "max_gap",
            "gain_settle",
            "start_tolerance",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.dwell > self.settle_window:
            raise ValueError("dwell must not be longer than settle_window")
        if self.steady_window > self.settle_window:
            raise ValueError("steady_window must not be longer than settle_window")
        if self.pre_roll < self.dwell:
            raise ValueError("pre_roll must be at least dwell")
        if self.start_tolerance > self.tolerance:
            raise ValueError("start_tolerance must not be wider than tolerance")
        if not 0 <= self.start_dwell < self.reset_timeout:
            raise ValueError("start_dwell must be 0 or more and below reset_timeout")
        if self.max_gap < self.sample_period:
            raise ValueError("max_gap must be at least sample_period")


@dataclass(frozen=True)
class TrialConfig:
    """A band and the timing to run it with.

    Parameters
    ----------
    band, timing
        See `BandSpec` and `TrialTiming`.
    on_abort
        What cleanup does after a failed or aborted trial, after restoring the
        approved gains and ramp rate: ``"return_to_start"`` writes `band.start`
        as the setpoint (without waiting); ``"heater_off"`` also sets the
        heater range to OFF.
    """

    band: BandSpec
    timing: TrialTiming
    on_abort: Literal["return_to_start", "heater_off"] = "return_to_start"

    def step_window(self, delta: float) -> float:
        """Seconds a step of `delta` K is observed."""
        return self.band.ramp_time(delta) + self.timing.settle_window

    def step_windows(self) -> tuple[float, ...]:
        return tuple(self.step_window(self.band.step) for _ in self.band.targets)

    def max_duration(self) -> float:
        """Upper bound on one trial's length, including the return to start."""
        return (
            self.timing.reset_timeout + self.timing.pre_roll + sum(self.step_windows())
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "band": asdict(self.band),
            "timing": asdict(self.timing),
            "on_abort": self.on_abort,
            "direction": self.band.direction,
            "targets": list(self.band.targets),
        }


_LIMIT_FIELDS = {
    "p": "allowed P range, e.g. [10, 150]",
    "i": "allowed I range, e.g. [1, 50]",
    "d": "allowed D range, e.g. [0, 20]",
    "min_temp": "lowest temperature a trial may command or reach (K)",
    "max_temp": "highest temperature a trial may command or reach (K)",
    "max_ramp_rate": "fastest ramp rate a trial may use (K/min)",
    "heater_ranges": "heater ranges trials may run with, e.g. ['RANGE 3']",
    "max_heater_current": "largest heater max current allowed during trials (A)",
    "max_trial_duration": "longest one trial may take, including reset (s)",
    "overshoot_abort": "abort when temperature passes the target by this much (K)",
    "approved_by": "name of the operator who approved these limits",
}


@dataclass(frozen=True, kw_only=True)
class OperatorLimits:
    """Bounds an operator has approved before any real trial.

    There are deliberately no defaults: every value is specific to the
    cryostat, sample mount and heater, and must come from the operator. Use
    `OperatorLimits.from_mapping` to build them from a config file; it names
    every missing value.

    These limits sit on top of, not instead of, the cryostat's own
    ``min_temp``/``max_temp`` and the controller's hardware limits.
    """

    p: tuple[float, float]
    i: tuple[float, float]
    d: tuple[float, float]
    min_temp: float
    max_temp: float
    max_ramp_rate: float
    heater_ranges: frozenset[Lakeshore336RangeSelect]
    max_heater_current: float
    max_trial_duration: float
    overshoot_abort: float
    approved_by: str

    def __post_init__(self) -> None:
        problems = []
        for name, hw in (
            ("p", LS336_P_RANGE),
            ("i", LS336_I_RANGE),
            ("d", LS336_D_RANGE),
        ):
            lo, hi = getattr(self, name)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                problems.append(f"{name} bounds {lo}, {hi} must be finite, low <= high")
            elif lo < hw[0] or hi > hw[1]:
                problems.append(
                    f"{name} bounds [{lo}, {hi}] are outside what the 336 accepts {hw}"
                )
        if not self.min_temp < self.max_temp:
            problems.append("min_temp must be below max_temp")
        for name in (
            "max_ramp_rate",
            "max_heater_current",
            "max_trial_duration",
            "overshoot_abort",
        ):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                problems.append(f"{name} must be positive")
        if not self.heater_ranges:
            problems.append("heater_ranges must name at least one range")
        if Lakeshore336RangeSelect.OFF in self.heater_ranges:
            problems.append("heater_ranges must not include OFF")
        if not self.approved_by.strip():
            problems.append("approved_by must name the approving operator")
        if problems:
            raise ValueError("Invalid operator limits:\n  " + "\n  ".join(problems))

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "OperatorLimits":
        """Build limits from e.g. a parsed YAML/JSON file.

        Raises ``ValueError`` naming every missing or unknown key, so an
        incomplete file never runs with guessed values.
        """
        missing = [k for k in _LIMIT_FIELDS if values.get(k) is None]
        unknown = sorted(set(values) - set(_LIMIT_FIELDS))
        if missing or unknown:
            lines = [f"missing {k}: {_LIMIT_FIELDS[k]}" for k in missing]
            lines += [f"unknown key {k!r}" for k in unknown]
            raise ValueError(
                "Operator limits are incomplete; ask the responsible operator "
                "for these values:\n  " + "\n  ".join(lines)
            )
        return cls(
            p=_pair(values["p"]),
            i=_pair(values["i"]),
            d=_pair(values["d"]),
            min_temp=float(values["min_temp"]),
            max_temp=float(values["max_temp"]),
            max_ramp_rate=float(values["max_ramp_rate"]),
            heater_ranges=frozenset(
                Lakeshore336RangeSelect(r) for r in values["heater_ranges"]
            ),
            max_heater_current=float(values["max_heater_current"]),
            max_trial_duration=float(values["max_trial_duration"]),
            overshoot_abort=float(values["overshoot_abort"]),
            approved_by=str(values["approved_by"]),
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["heater_ranges"] = sorted(r.value for r in self.heater_ranges)
        return out


def _pair(value: Iterable[float]) -> tuple[float, float]:
    lo, hi = (float(v) for v in value)
    return (lo, hi)


def check_gains(gains: Gains, limits: OperatorLimits) -> None:
    """Raise ``ValueError`` if `gains` are outside the approved bounds."""
    bad = [
        f"{name.upper()}={value:g} not in [{lo:g}, {hi:g}]"
        for name, value, (lo, hi) in (
            ("p", gains.p, limits.p),
            ("i", gains.i, limits.i),
            ("d", gains.d, limits.d),
        )
        if not lo <= value <= hi
    ]
    if bad:
        raise ValueError("Gains outside the approved limits: " + ", ".join(bad))


def check_trial(
    config: TrialConfig,
    limits: OperatorLimits,
    *,
    cryostat_min_temp: float,
    cryostat_max_temp: float,
) -> None:
    """Raise ``ValueError`` listing every way `config` breaks the limits.

    Checks endpoints against both the operator limits and the cryostat's own
    range, the ramp rate, and the worst-case trial duration.
    """
    band = config.band
    problems = []
    lo = max(limits.min_temp, cryostat_min_temp)
    hi = min(limits.max_temp, cryostat_max_temp)
    for name, value in (("start", band.start), ("stop", band.stop)):
        if not lo <= value <= hi:
            problems.append(
                f"{name} {value:g} K is outside the allowed [{lo:g}, {hi:g}] K"
            )
    if band.ramp_rate > limits.max_ramp_rate:
        problems.append(
            f"ramp_rate {band.ramp_rate:g} K/min exceeds {limits.max_ramp_rate:g} K/min"
        )
    duration = config.max_duration()
    if duration > limits.max_trial_duration:
        problems.append(
            f"trial may take {duration:.0f} s, more than the approved "
            f"{limits.max_trial_duration:.0f} s"
        )
    if config.timing.tolerance >= abs(band.step):
        problems.append("tolerance must be smaller than the step")
    if problems:
        raise ValueError("Trial not allowed:\n  " + "\n  ".join(problems))
