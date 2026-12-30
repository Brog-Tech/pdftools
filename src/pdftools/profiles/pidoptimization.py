"""Unattended overnight PID optimization on the PDF cryostat.

Runs a baseline with the approved PID table, then a series of candidate gains
chosen by Bayesian optimization, over one temperature band. There are no live
tables or plots. Nothing is installed: the approved gains are back in force
after every trial, and the results are for review.

Run it from a terminal, inside tmux or screen so it survives a logout, with no
other bluesky session driving the cryostat::

    python -m pdftools.profiles.pidoptimization --check   # reads only
    python -m pdftools.profiles.pidoptimization           # the real thing

Press Ctrl-C once (or send SIGTERM) to stop it early, then wait: within a few
seconds the approved gains are restored and the setpoint goes back to the
start of the band. ``kill -9`` skips that and leaves the gains under test on.

Everything is saved after each trial in ``~/pid_optimization/<date_time>/``:

``results.csv``
    One row per scored trial, with its gains, scores and whether it is on the
    Pareto front (no other trial is better on every objective).
``samples/<trial_id>.csv``
    Every reading of each completed trial.
``run.log``, ``ax.json``
    What happened, and the optimizer's state.
"""

import argparse
import csv
import logging
import os
import signal
import threading
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import bluesky.plan_stubs as bps
import yaml
from bluesky.callbacks.core import make_callback_safe
from bluesky.run_engine import RunEngine
from bluesky.utils import MsgGenerator
from ophyd_async.core import init_devices

import pdftools.pid_tuning
from pdftools.lakeshore import Cryostat, Lakeshore336
from pdftools.pid_tuning import (
    BandSpec,
    BandTuning,
    OperatorLimits,
    TrialConfig,
    TrialTiming,
    make_ax_optimizer,
)
from pdftools.pid_tuning.config import check_trial
from pdftools.pid_tuning.plans import condition_problems, read_conditions

LIMITS_FILE = Path(pdftools.pid_tuning.__file__).with_name("pid_limits.yaml")

# Heating 275 -> 285 -> 295 K, all inside the 270-300 K entry of the table.
START, STOP, STEP = 275.0, 295.0, 10.0
RAMP_RATE = 6.0  # K/min, the Cryostat default
ITERATIONS = 50
MAX_HOURS = 24.0

# Search box: about a factor of three either side of the current (26, 5, 3).
SEARCH_BOUNDS = {"P": (10.0, 80.0), "I": (2.0, 40.0), "D": (0.0, 30.0)}

# Three objectives rather than the default five: 25 trials cannot map a
# five-way trade-off. The other scores are still saved in results.csv.
OBJECTIVES = ("overshoot_worst", "settling_time_worst", "steady_std_worst")

# Lakeshore336.create_loop() waits for 5 s in tolerance by default. Tuning
# needs longer, to see slow swings die out.
LAKESHORE_SETTLE_TIME = 5.0
TIMING = TrialTiming(
    tolerance=1,  # K
    dwell=LAKESHORE_SETTLE_TIME + 25.0,  # s in tolerance to count as settled
    settle_window=180.0,  # s observed after each setpoint ramp
    steady_window=60.0,  # s at the end of each step
    pre_roll=120.0,  # s held at the start with the gains under test
    reset_timeout=3600.0,  # s to reach the start; ~26 min of ramp from 120 K
    sample_period=1.0,
)

# Tighter than the operator limits, because nobody is watching.
OVERSHOOT_ABORT = 10.0  # K past a target
HEADROOM = 15.0  # K above the band

log = logging.getLogger("pidoptimization")


def unattended_limits(limits: OperatorLimits, config: TrialConfig) -> OperatorLimits:
    """The operator's limits, tightened (never widened) for an unattended run."""
    return replace(
        limits,
        overshoot_abort=min(limits.overshoot_abort, OVERSHOOT_ABORT),
        max_temp=min(limits.max_temp, config.band.upper + HEADROOM),
        max_trial_duration=min(limits.max_trial_duration, config.max_duration() + 600),
    )


def save_results(tuning: BandTuning, out: Path) -> None:
    """Write every trial so far; called after each one."""
    (out / "samples").mkdir(exist_ok=True)
    for result in tuning.acquisition.results:
        path = out / "samples" / f"{result.trial_id}.csv"
        if path.exists():
            continue
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stream", *next(iter(result.samples.values()))])
            for stream, columns in result.samples.items():
                for row in zip(*columns.values(), strict=True):
                    writer.writerow([stream, *row])

    records = tuning.evaluation.records
    if records:
        best = {r.trial_id for r in tuning.pareto()}
        rows = [{"pareto": r.trial_id in best, **r.row()} for r in records]
        tmp = out / "results.csv.tmp"
        with tmp.open("w", newline="") as f:
            table = csv.DictWriter(f, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)
        tmp.replace(out / "results.csv")
    tuning.optimizer.checkpoint()


def log_summary(tuning: BandTuning) -> None:
    best = {r.trial_id for r in tuning.pareto()}
    log.info("Trials (* = on the Pareto front):")
    for rec in tuning.evaluation.records:
        row = rec.row()
        log.info(
            "%s %s P=%-5.4g I=%-5.4g D=%-5.4g %-9s overshoot %.3f K  settle %.0f s  "
            "steady std %.4f K%s",
            "*" if rec.trial_id in best else " ",
            rec.trial_id,
            row["P"],
            row["I"],
            row["D"],
            row["status"],
            row["overshoot_worst"],
            row["settling_time_worst"],
            row["steady_std_worst"],
            "  (baseline)" if rec.is_baseline else "",
        )


def make_tuning(
    cryostat: Cryostat, config: TrialConfig, limits: OperatorLimits, out: Path
) -> BandTuning:
    return BandTuning.create(
        cryostat,
        config,
        limits,
        make_ax_optimizer(
            limits,
            OBJECTIVES,
            bounds=SEARCH_BOUNDS,
            checkpoint_path=str(out / "ax.json"),
        ),
        objectives=OBJECTIVES,
        md={"operator": limits.approved_by, "unattended": True},
    )


def run(
    RE: RunEngine,
    tuning: BandTuning,
    out: Path,
    *,
    iterations: int,
    max_hours: float,
    retry_delay: float = 60.0,
) -> bool:
    """Run the optimization, always ending with a summary. True if it completed.

    SIGINT, SIGTERM and SIGHUP stop it through the plan's own abort, so `RE`
    must have been made without bluesky's Ctrl-C handler
    (``context_managers=[]``).
    """
    finished = []
    stop = threading.Event()

    def request_stop(signum: int, frame: object) -> None:
        log.warning("Stop requested; restoring the approved gains, please wait")
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, request_stop)
    tuning.acquisition.stop_requested = stop.is_set

    def plan() -> MsgGenerator[None]:
        reason = yield from tuning.optimize_unattended(
            iterations,
            max_duration=max_hours * 3600,
            retry_delay=retry_delay,
            after_trial=lambda: save_results(tuning, out),
        )
        finished.append(reason)

    try:
        RE(plan())
    except Exception:
        log.exception("Stopped early")
    # Normal Ctrl-C again once the hardware is safe.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    log.info("Finished: %s", finished[0] if finished else "stopped early")
    save_results(tuning, out)
    log_summary(tuning)
    log.info("Results are in %s", out)
    return bool(finished)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m pdftools.profiles.pidoptimization",
        description="Unattended PID optimization over one temperature band.",
    )
    parser.add_argument("--start", type=float, default=START, help="K")
    parser.add_argument("--stop", type=float, default=STOP, help="K")
    parser.add_argument("--step", type=float, default=STEP, help="K, negative cools")
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument(
        "--max-hours", type=float, default=MAX_HOURS, help="start no trial after this"
    )
    parser.add_argument(
        "--check", action="store_true", help="read the setup, write nothing, and exit"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = TrialConfig(
        band=BandSpec(args.start, args.stop, args.step, RAMP_RATE), timing=TIMING
    )
    limits = unattended_limits(
        OperatorLimits.from_mapping(yaml.safe_load(LIMITS_FILE.read_text())), config
    )

    out = Path.home() / "pid_optimization" / f"{datetime.now():%Y-%m-%d_%H%M%S}"
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if not args.check:
        out.mkdir(parents=True)
        handlers.append(logging.FileHandler(out / "run.log"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per tiled request

    # The RunEngine must exist before the devices: they connect on its loop.
    # No context managers: run() handles Ctrl-C itself.
    RE = RunEngine(
        {"facility": "NSLS-II", "group": "PDF", "beamline_id": "28-ID-1"},
        context_managers=[],
    )
    with init_devices():
        lake = Lakeshore336("XF:28ID1-ES{LS336:1", name="lake")
        cryostat = Cryostat(lake.create_loop(1, lake.input_c), name="cryostat")

    check_trial(
        config,
        limits,
        cryostat_min_temp=cryostat.min_temp,
        cryostat_max_temp=cryostat.max_temp,
    )
    typical = (
        config.band.ramp_time(config.band.stop - config.band.start)
        + TIMING.dwell
        + TIMING.pre_roll
        + sum(config.step_windows())
    )
    log.info("Targets %s K from %g K", list(config.band.targets), config.band.start)
    log.info(
        "At least %.0f min per trial, %.1f h for a baseline and %d candidates",
        typical / 60,
        typical * (args.iterations + 1) / 3600,
        args.iterations,
    )
    log.info("Search box %s", SEARCH_BOUNDS)
    log.info(
        "Stops above %g K, or %g K past a target",
        limits.max_temp,
        limits.overshoot_abort,
    )

    setup: dict = {}

    def read_setup() -> MsgGenerator[None]:
        setup.update((yield from read_conditions(cryostat)))
        setup["temperature"] = yield from bps.rd(cryostat.loop_input.temp)

    RE(read_setup())
    log.info("Setup: %s", setup)
    problems = condition_problems(setup, cryostat, limits)
    if problems:
        log.error("Not ready: %s", "; ".join(problems))
        return 1
    if args.check:
        log.info("Ready. Nothing was written.")
        return 0

    # Tiled keeps an SQLite file, which is unreliable on the NFS home, so it
    # goes on local disk. A tiled error must not end the night: the samples
    # are also saved as CSV.
    from bluesky_tiled_plugins import TiledWriter
    from tiled.client import simple

    tiled_dir = Path("/var/tmp") / f"pid_optimization_{os.getuid()}"
    tiled_dir.mkdir(mode=0o700, exist_ok=True)
    RE.subscribe(make_callback_safe(TiledWriter(simple(str(tiled_dir), quiet=True))))
    log.info("Runs are also written to tiled in %s", tiled_dir)

    tuning = make_tuning(cryostat, config, limits, out)
    done = run(RE, tuning, out, iterations=args.iterations, max_hours=args.max_hours)
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
