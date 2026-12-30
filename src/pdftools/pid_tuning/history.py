"""Read historical cryostat logs (pv_logging_tools / pvlog CSV files).

File format, as written by ``pvlog`` and the older ``epics_logger.py``::

    # optional free-text notes
    # pvlog: optional metadata
    epoch,time-since,<column>,<column>,...

- ``epoch`` is the logging computer's wall clock (seconds since 1970, UTC)
  at each tick; values are the latest monitor update of each PV, not
  timestamps from the IOC.
- Empty fields are disconnected PVs (read as NaN). Older files may repeat
  the header part-way through or contain NUL bytes from interrupted writes;
  both are skipped and reported.
- Enum PVs are logged as their index: ``Range RBV`` 0 = OFF, 1-3 = RANGE 1-3,
  and ``Input Channel for test`` (``Out-Sel``) 0 = none, 1-4 = inputs A-D,
  following Lake Shore's own input numbering and the order of
  `Lakeshore336LoopInput`.

Historical data can test the scoring code and, when a run really is
comparable to a planned trial (same targets, ramp rate, sensor, heater range
and constant gains), give the optimizer a starting point. It cannot predict
how untested gains would behave. Some historical runs were taken with faulty
equipment, so seeding is only done after an operator has confirmed the
specific runs (see `BandTuning.seed`).
"""

import csv
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from pdftools.pid_tuning.config import (
    LS336_D_RANGE,
    LS336_I_RANGE,
    LS336_P_RANGE,
    Gains,
    TrialConfig,
)
from pdftools.pid_tuning.scoring import (
    ScoreSpec,
    StepWindow,
    TrialMetrics,
    score_trial,
)

# Column names from pv_logging_tools/configs/lakeshore336.yaml.
CHANNEL_COLUMNS = {
    "A": "Sample Holder Cernox (K)",
    "B": "Cold Finger (K)",
    "C": "Sample Holder Si (K)",
    "D": "Cryostat Stinger-412 (K)",
}
SETPOINT = "Setpoint RBV (K)"
OUTPUT = "Output (%)"
P_GAIN, I_GAIN, D_GAIN = "P RBV", "I RBV", "D RBV"
RAMP = "Ramp Rate (degC/min)"  # a rate in degC/min equals one in K/min
RANGE = "Range RBV"
INPUT = "Input Channel for test"
INPUT_CODES = {0: None, 1: "A", 2: "B", 3: "C", 4: "D"}

# Temperatures outside this are treated as invalid readings, not data.
PLAUSIBLE_K = (0.5, 650.0)


@dataclass
class LogData:
    """Columns of one log file, as float arrays, plus what was fixed on load."""

    path: Path | None
    columns: dict[str, np.ndarray]
    notes: list[str] = field(default_factory=list)
    load_warnings: list[str] = field(default_factory=list)

    @property
    def t(self) -> np.ndarray:
        return self.columns["epoch"]

    def __contains__(self, name: str) -> bool:
        return name in self.columns

    def start_end(self) -> tuple[datetime, datetime] | None:
        t = self.t[np.isfinite(self.t)]
        if not t.size:
            return None
        return (
            datetime.fromtimestamp(float(t.min()), UTC),
            datetime.fromtimestamp(float(t.max()), UTC),
        )


def _to_float(text: str) -> float:
    text = text.strip()
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def load_pvlog_csv(source: str | Path | bytes) -> LogData:
    """Load a pvlog CSV file (path or raw bytes).

    Comment lines before the header become `notes`; NUL bytes, repeated
    headers, short or long rows and unparsable numbers are dropped or set to
    NaN and listed in `load_warnings`.
    """
    path = None
    if isinstance(source, bytes):
        raw = source
    else:
        path = Path(source)
        raw = path.read_bytes()
    warnings: list[str] = []
    if b"\x00" in raw:
        n_nul = raw.count(b"\x00")
        warnings.append(f"removed {n_nul} NUL byte(s)")
        raw = raw.replace(b"\x00", b"")
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    notes = []
    start = 0
    while start < len(lines) and (
        lines[start].startswith("#") or not lines[start].strip()
    ):
        if lines[start].strip():
            notes.append(lines[start].lstrip("#").strip())
        start += 1
    if start >= len(lines):
        raise ValueError(f"{path or 'data'}: no header found")
    reader = csv.reader(io.StringIO("\n".join(lines[start:])))
    header = [h.strip() for h in next(reader)]
    if header[:2] != ["epoch", "time-since"]:
        raise ValueError(
            f"{path or 'data'}: header starts {header[:2]}, expected epoch,time-since"
        )
    rows: list[list[float]] = []
    repeated = bad_len = bad_num = 0
    for row in reader:
        if not row:
            continue
        if [c.strip() for c in row] == header:
            repeated += 1
            continue
        if len(row) != len(header):
            bad_len += 1
            continue
        values = [_to_float(c) for c in row]
        bad_num += sum(
            1 for c, v in zip(row, values, strict=True) if c.strip() and math.isnan(v)
        )
        rows.append(values)
    if repeated:
        warnings.append(f"skipped {repeated} repeated header line(s)")
    if bad_len:
        warnings.append(f"skipped {bad_len} row(s) with the wrong number of fields")
    if bad_num:
        warnings.append(f"{bad_num} value(s) were not numbers and became NaN")
    data = np.array(rows, dtype=float).reshape(len(rows), len(header))
    columns = {name: data[:, k] for k, name in enumerate(header)}
    return LogData(path=path, columns=columns, notes=notes, load_warnings=warnings)


def validate_log(log: LogData) -> list[str]:
    """Problems with timestamps, units and value ranges. Empty means none found.

    These are checks for obviously broken data, not proof that the
    equipment was working when the file was written.
    """
    issues = list(log.load_warnings)
    t = log.t
    if t.size < 2:
        return issues + ["fewer than two rows"]
    finite = np.isfinite(t)
    if not finite.all():
        issues.append(f"{int((~finite).sum())} row(s) without a time")
    dt = np.diff(t[finite])
    if (dt < 0).any():
        issues.append(f"time goes backwards {int((dt < 0).sum())} time(s)")
    if (dt == 0).any():
        issues.append(f"{int((dt == 0).sum())} duplicate timestamp(s)")
    positive = dt[dt > 0]
    if positive.size:
        median = float(np.median(positive))
        big = positive > 5 * median
        if big.any():
            issues.append(
                f"{int(big.sum())} gap(s) over 5x the {median:.3g} s sample "
                f"interval (longest {positive.max():.0f} s)"
            )
    if t[finite].size and not (1.0e9 < t[finite].min() and t[finite].max() < 4.0e9):
        issues.append("epoch column does not look like Unix seconds")
    if "time-since" in log:
        since = log.columns["time-since"]
        ok = np.isfinite(since) & finite
        if ok.any():
            drift = np.abs((t[ok] - t[ok][0]) - (since[ok] - since[ok][0]))
            if drift.max() > 1.0:
                issues.append(
                    f"time-since disagrees with epoch by up to {drift.max():.1f} s"
                )
    for ch, name in CHANNEL_COLUMNS.items():
        if name not in log:
            continue
        v = log.columns[name]
        nan = int(np.isnan(v).sum())
        if nan:
            issues.append(f"{name} (input {ch}): {nan} missing value(s)")
        fv = v[np.isfinite(v)]
        out = int(((fv < PLAUSIBLE_K[0]) | (fv > PLAUSIBLE_K[1])).sum())
        if out:
            issues.append(
                f"{name} (input {ch}): {out} value(s) outside {PLAUSIBLE_K} K"
            )
    for name, (lo, hi) in (
        (OUTPUT, (0.0, 100.0)),
        (P_GAIN, LS336_P_RANGE),
        (I_GAIN, LS336_I_RANGE),
        (D_GAIN, LS336_D_RANGE),
        (RAMP, (0.0, 100.0)),
    ):
        if name not in log:
            continue
        v = log.columns[name]
        fv = v[np.isfinite(v)]
        out = int(((fv < lo) | (fv > hi)).sum())
        if out:
            issues.append(f"{name}: {out} value(s) outside [{lo:g}, {hi:g}]")
    if INPUT in log:
        codes = {int(c) for c in log.columns[INPUT][np.isfinite(log.columns[INPUT])]}
        unknown = codes - set(INPUT_CODES)
        if unknown:
            issues.append(f"{INPUT}: unknown code(s) {sorted(unknown)}")
        if len(codes) > 1:
            issues.append(f"control input changed during the log: {sorted(codes)}")
    return issues


def control_channel(log: LogData, channel: str | None = None) -> str:
    """The input letter the loop controlled on.

    Taken from `channel` if given, else from the ``Input Channel for test``
    column, which must hold one value for the whole file.
    """
    if channel is not None:
        if channel not in CHANNEL_COLUMNS:
            raise ValueError(f"channel must be one of {sorted(CHANNEL_COLUMNS)}")
        return channel
    if INPUT not in log:
        raise ValueError(
            f"{log.path}: no {INPUT!r} column; pass channel= (A-D) for this file"
        )
    codes = {int(c) for c in log.columns[INPUT][np.isfinite(log.columns[INPUT])]}
    if len(codes) != 1:
        raise ValueError(f"{log.path}: control input is ambiguous ({sorted(codes)})")
    letter = INPUT_CODES.get(codes.pop())
    if letter is None:
        raise ValueError(f"{log.path}: loop had no input selected")
    return letter


@dataclass(frozen=True)
class HistoricalStep:
    """A setpoint change found in a log, with the conditions it ran under."""

    window: StepWindow
    channel: str
    gains: Gains | None  # None if the gains changed during the step
    heater_range: float
    ramped_readback: bool  # setpoint readback moved over several samples


def _value_at(log: LogData, name: str, k: int) -> float:
    return float(log.columns[name][k]) if name in log else math.nan


def segment_steps(
    log: LogData,
    *,
    channel: str | None = None,
    min_step: float = 0.5,
    merge_gap: float | None = None,
    min_hold: float = 60.0,
) -> list[HistoricalStep]:
    """Split a log into steps at each setpoint change.

    Consecutive setpoint changes closer together than `merge_gap` seconds
    (default 3 sample intervals) are one step, so a readback that ramps is
    treated the same as one that jumps; its final value is the target. A
    step starts at the first sample showing the new setpoint (up to one
    sample after the real write) and lasts until the next step starts or the
    file ends. Steps under `min_step` K or shorter than `min_hold` seconds
    are left out.
    """
    channel = control_channel(log, channel)
    t = log.t
    sp = log.columns[SETPOINT]
    ok = np.isfinite(t) & np.isfinite(sp)
    idx = np.flatnonzero(ok)
    if idx.size < 2:
        return []
    ts, sps = t[idx], sp[idx]
    if merge_gap is None:
        dt = np.diff(ts)
        merge_gap = 3.0 * float(np.median(dt[dt > 0])) if (dt > 0).any() else 3.0
    changed = np.flatnonzero(np.abs(np.diff(sps)) > 1e-6) + 1  # first new sample
    groups: list[list[int]] = []
    for c in changed:
        if groups and ts[c] - ts[groups[-1][-1]] <= merge_gap:
            groups[-1].append(int(c))
        else:
            groups.append([int(c)])
    steps = []
    for g, members in enumerate(groups):
        first, last = members[0], members[-1]
        previous, target = float(sps[first - 1]), float(sps[last])
        t_start = float(ts[first])
        t_end = float(ts[groups[g + 1][0]]) if g + 1 < len(groups) else float(ts[-1])
        if abs(target - previous) < min_step or t_end - t_start < min_hold:
            continue
        k0 = int(idx[first])
        in_step = (t >= t_start) & (t <= t_end)
        gains = None
        if all(n in log for n in (P_GAIN, I_GAIN, D_GAIN)):
            pid = np.stack([log.columns[n][in_step] for n in (P_GAIN, I_GAIN, D_GAIN)])
            pid = pid[:, np.isfinite(pid).all(axis=0)]
            if pid.size and np.ptp(pid, axis=1).max() <= 0.05:
                gains = Gains(*(float(v) for v in pid[:, 0]))
        steps.append(
            HistoricalStep(
                window=StepWindow(
                    index=len(steps),
                    previous_target=previous,
                    target=target,
                    t_start=t_start,
                    t_end=t_end,
                    ramp_rate=_value_at(log, RAMP, k0) or None,
                ),
                channel=channel,
                gains=gains,
                heater_range=_value_at(log, RANGE, k0),
                ramped_readback=len(members) > 1,
            )
        )
    return steps


def score_log_steps(
    log: LogData, steps: Sequence[HistoricalStep], spec: ScoreSpec
) -> TrialMetrics:
    """Score every step of a log with the same functions used for trials."""
    channel = steps[0].channel if steps else control_channel(log)
    return score_trial(
        log.t, log.columns[CHANNEL_COLUMNS[channel]], [s.window for s in steps], spec
    )


def comparability_problems(
    steps: Sequence[HistoricalStep],
    config: TrialConfig,
    *,
    channel: str,
    heater_range: float,
    ramp_tol: float = 0.05,
) -> list[str]:
    """Why these consecutive steps are not a fair stand-in for a trial.

    They must visit exactly the band's targets from its start, at its ramp
    rate, with one constant set of gains, on the same input and heater
    range, and each step must last at least the trial's step window.
    """
    band = config.band
    out = []
    if len(steps) != band.n_steps:
        return [f"{len(steps)} steps, band has {band.n_steps}"]
    expected_prev = (band.start, *band.targets[:-1])
    for s, prev, target in zip(steps, expected_prev, band.targets, strict=True):
        w = s.window
        if abs(w.previous_target - prev) > 1e-6 or abs(w.target - target) > 1e-6:
            out.append(
                f"step {w.previous_target:g}->{w.target:g} K, "
                f"want {prev:g}->{target:g} K"
            )
        if w.ramp_rate is None or abs(w.ramp_rate - band.ramp_rate) > ramp_tol:
            out.append(f"ramp {w.ramp_rate} K/min, want {band.ramp_rate:g}")
        if w.duration < config.step_window(target - prev):
            out.append(f"step to {target:g} K lasted {w.duration:.0f} s, too short")
        if s.channel != channel:
            out.append(f"input {s.channel}, want {channel}")
        if s.heater_range != heater_range:
            out.append(f"heater range {s.heater_range:g}, want {heater_range:g}")
    gains = {s.gains for s in steps}
    if None in gains or len(gains) != 1:
        out.append(f"gains not constant across the run: {gains}")
    return out


def historical_trial(
    log: LogData, steps: Sequence[HistoricalStep], config: TrialConfig
) -> TrialMetrics:
    """Score comparable steps exactly as a trial would be scored.

    Each step is cut to the trial's window length so the horizon matches.
    """
    windows = [
        StepWindow(
            index=k,
            previous_target=s.window.previous_target,
            target=s.window.target,
            t_start=s.window.t_start,
            t_end=s.window.t_start
            + config.step_window(s.window.target - s.window.previous_target),
            ramp_rate=config.band.ramp_rate,
        )
        for k, s in enumerate(steps)
    ]
    channel = steps[0].channel
    return score_trial(
        log.t,
        log.columns[CHANNEL_COLUMNS[channel]],
        windows,
        ScoreSpec.from_timing(config.timing),
    )


def seed_points(
    candidates: Sequence[tuple[LogData, Sequence[HistoricalStep]]],
    config: TrialConfig,
    objectives: Sequence[str],
    *,
    channel: str,
    heater_range: float,
) -> tuple[list[dict[str, float]], list[str]]:
    """Optimizer points from comparable historical runs, and what was rejected.

    Returns ``(points, rejected)``. Only runs with no comparability problems
    and a valid score become points; every rejected run is listed with its
    reasons. Pass the points to `BandTuning.seed` only after an operator has
    confirmed those runs were taken with working equipment.
    """
    points, rejected = [], []
    for log, steps in candidates:
        label = f"{log.path}@{steps[0].window.t_start:.0f}" if steps else str(log.path)
        problems = comparability_problems(
            steps, config, channel=channel, heater_range=heater_range
        )
        if problems:
            rejected.append(f"{label}: " + "; ".join(problems))
            continue
        metrics = historical_trial(log, steps, config)
        if metrics.status == "invalid":
            rejected.append(f"{label}: cannot be scored")
            continue
        gains = steps[0].gains
        assert gains is not None
        summary = metrics.summary()
        points.append(
            {
                "P": gains.p,
                "I": gains.i,
                "D": gains.d,
                **{o: summary[o] for o in objectives},
            }
        )
    return points, rejected


def plot_log(
    log: LogData,
    steps: Sequence[HistoricalStep] = (),
    *,
    channel: str | None = None,
    tolerance: float | None = None,
    title: str | None = None,
    path: str | Path | None = None,
) -> Any:
    """Diagnostic figure: temperatures and setpoint, gains, heater output.

    Marks each step start, its reference trajectory and, if given, the
    tolerance band around each target. Saves to `path` if given and returns
    the matplotlib Figure.
    """
    import matplotlib

    if path is not None:
        matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    channel = control_channel(log, channel)
    t0 = float(np.nanmin(log.t))
    tm = (log.t - t0) / 60.0
    fig, (ax_t, ax_g, ax_o) = plt.subplots(
        3, 1, sharex=True, figsize=(11, 8), height_ratios=(3, 1, 1)
    )
    for ch, name in CHANNEL_COLUMNS.items():
        if name in log:
            ax_t.plot(
                tm,
                log.columns[name],
                lw=1.6 if ch == channel else 0.7,
                alpha=1.0 if ch == channel else 0.5,
                label=f"{ch}: {name}" + (" (control)" if ch == channel else ""),
            )
    if SETPOINT in log:
        ax_t.plot(tm, log.columns[SETPOINT], "k--", lw=0.9, label="setpoint readback")
    for s in steps:
        w = s.window
        x0 = (w.t_start - t0) / 60.0
        ax_t.axvline(x0, color="0.6", lw=0.6)
        tt = np.linspace(w.t_start, w.t_end, 200)
        ax_t.plot((tt - t0) / 60.0, w.reference(tt), color="tab:red", lw=0.8)
        if tolerance:
            ax_t.fill_between(
                [x0, (w.t_end - t0) / 60.0],
                w.target - tolerance,
                w.target + tolerance,
                color="tab:green",
                alpha=0.15,
                lw=0,
            )
    ax_t.set_ylabel("Temperature (K)")
    ax_t.legend(fontsize=7, loc="best")
    for name in (P_GAIN, I_GAIN, D_GAIN):
        if name in log:
            ax_g.plot(tm, log.columns[name], label=name.split()[0])
    ax_g.set_ylabel("Gain")
    ax_g.legend(fontsize=7, ncols=3)
    if OUTPUT in log:
        ax_o.plot(tm, log.columns[OUTPUT], color="tab:purple")
    ax_o.set_ylabel("Heater (%)")
    ax_o.set_xlabel("Minutes since start of log")
    span = log.start_end()
    fig.suptitle(
        title
        or f"{log.path.name if log.path else 'log'}"
        + (f"  {span[0]:%Y-%m-%d %H:%M} UTC" if span else "")
    )
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=120)
    return fig


def describe_log(log: LogData) -> dict[str, Any]:
    """Short factual summary (time span, sample interval, columns)."""
    span = log.start_end()
    dt = np.diff(log.t[np.isfinite(log.t)])
    return {
        "path": str(log.path),
        "rows": int(log.t.size),
        "start_utc": span[0].isoformat() if span else None,
        "end_utc": span[1].isoformat() if span else None,
        "median_interval_s": float(np.median(dt[dt > 0])) if (dt > 0).any() else None,
        "columns": list(log.columns),
        "notes": log.notes,
    }


__all__ = [
    "CHANNEL_COLUMNS",
    "HistoricalStep",
    "LogData",
    "comparability_problems",
    "control_channel",
    "describe_log",
    "historical_trial",
    "load_pvlog_csv",
    "plot_log",
    "score_log_steps",
    "seed_points",
    "segment_steps",
    "validate_log",
]
