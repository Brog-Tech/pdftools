"""Unattended overnight PID optimization on the PDF cryostat.

Heats up one temperature band and cools back down it, over and over, tuning
the heating and the cooling gains as two separate problems. Each direction
starts with a baseline using its approved PID table; after that every leg tries
one set of gains, chosen by that direction's own Bayesian optimizer. There are
no live tables or plots. Nothing is installed: the approved gains are back in force
after every trial, and the results are for review.

Run it from a terminal, inside tmux or screen so it survives a logout, with no
other bluesky session driving the cryostat::

    python -m pdftools.profiles.pidoptimization --check   # reads only
    python -m pdftools.profiles.pidoptimization           # the real thing

Press Ctrl-C once (or send SIGTERM) to stop it early, then wait: within a few
seconds the approved gains are restored and the setpoint goes back to the
start of the leg it was on. ``kill -9`` skips that and leaves the gains under test on.

To carry on from earlier sessions, name their folders (all of them: a session
saves only its own trials)::

    python -m pdftools.profiles.pidoptimization --resume 2026-12-29_193917

Their candidates are scored again from the saved readings with today's settings
and given to the optimizers before the first trial. Each direction still
runs a new baseline and ``--iterations`` new candidates. Add ``--check`` to see
what would be used.

Tiled gets one run per trial, failed ones included: every reading (``reset``,
``pre_roll`` and ``primary`` streams), the scores (``step_scores`` and
``trial_scores`` streams) and the gains, band, timing and limits (metadata
``pid_tuning``). All runs of one session share the metadata key
``pid_session``. They go to a private catalog on this machine unless
``--tiled URI`` names a server (its key is read from ``TILED_API_KEY``).

These are also saved after each trial in ``~/pid_optimization/<date_time>/``:

``results_heating.csv``, ``results_cooling.csv``
    One row per scored trial, with its gains, scores and whether it is on that
    direction's Pareto front (no other trial is better on every objective).
``samples/<trial_id>.csv``
    Every reading of each completed trial.
``run.log``, ``ax_heating.json``, ``ax_cooling.json``
    What happened, and the optimizers' states.
``tiled_backup/``
    The documents of any run that tiled refused; normally empty.
"""

import argparse
import csv
import logging
import os
import signal
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import bluesky.plan_stubs as bps
import numpy as np
import yaml
from bluesky.callbacks.buffer import BufferingWrapper
from bluesky.run_engine import RunEngine
from bluesky.utils import MsgGenerator
from ophyd_async.core import init_devices

import pdftools.pid_tuning
from pdftools.lakeshore import Cryostat, Lakeshore336
from pdftools.pid_tuning import (
    BandSpec,
    BandTuning,
    Gains,
    OperatorLimits,
    RoundTripTuning,
    ScoreSpec,
    TrialConfig,
    TrialTiming,
    make_ax_optimizer,
)
from pdftools.pid_tuning.config import check_trial
from pdftools.pid_tuning.plans import condition_problems, read_conditions
from pdftools.pid_tuning.scoring import StepWindow, score_trial

OUTPUT = Path.home() / "pid_optimization"
LIMITS_FILE = Path(pdftools.pid_tuning.__file__).with_name("pid_limits.yaml")

# Heating 275 -> 285 -> 295 K, then cooling 295 -> 285 -> 275 K. Each direction
# stays inside one entry of its table.
START, STOP, STEP = 275.0, 295.0, 10.0
RAMP_RATE = 6.0  # K/min, the Cryostat default
ITERATIONS = 5  # scored candidates in each direction
MAX_HOURS = 6.0

# Search boxes, per direction. The approved gains are (26, 5, 3) for heating and
# (35, 8, 3) for cooling here.
SEARCH_BOUNDS = {
    "heating": {"P": (10.0, 80.0), "I": (2.0, 40.0), "D": (0.0, 30.0)},
    "cooling": {"P": (12.0, 100.0), "I": (2.0, 40.0), "D": (0.0, 30.0)},
}

# Three objectives rather than the default five: 25 trials cannot map a
# five-way trade-off. The other scores are still saved.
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
    # The approved gains must bring it this close, for this long, before the
    # gains under test take over. Tighter than `tolerance`, so that a trial does
    # not start part way through recovering from the leg before.
    start_tolerance=1,  # K
    start_dwell=60.0,  # s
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


def save_results(tuning: RoundTripTuning, out: Path) -> None:
    """Write every trial so far; called after each one."""
    for t in tuning.tunings:
        save_direction(t, out)


def save_direction(tuning: BandTuning, out: Path) -> None:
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
        path = out / f"results_{tuning.config.band.direction}.csv"
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as f:
            table = csv.DictWriter(f, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)
        tmp.replace(path)
    tuning.optimizer.checkpoint()


def log_summary(tuning: BandTuning) -> None:
    best = {r.trial_id for r in tuning.pareto()}
    log.info("%s trials (* = on the Pareto front):", tuning.config.band.direction)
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


def rescore(samples: Path, config: TrialConfig) -> dict[str, float]:
    """Score a saved trial again with `config`. ValueError if it does not fit."""
    with samples.open(newline="") as f:
        readings = list(csv.DictReader(f))
    rows = [r for r in readings if r["stream"] == "primary"]
    before = [r for r in readings if r["stream"] == "pre_roll"]
    if not rows or not before:
        raise ValueError("no readings")

    def column(name: str) -> np.ndarray:
        return np.array([float(r[name]) for r in rows])

    band = config.band
    index, target, started = map(column, ("step_index", "step_target", "step_start"))
    first = np.unique(index, return_index=True)[1]
    if not np.allclose(column("ramp"), band.ramp_rate):
        raise ValueError("another ramp rate")
    # The setpoint of the readings before the first step is where the leg began.
    route = [float(before[-1]["setpoint"]), *target[first]]
    wanted = [band.start, *band.targets]
    if len(route) != len(wanted) or not np.allclose(route, wanted):
        raise ValueError(f"another band: {[float(v) for v in route]} K")

    steps = [
        StepWindow(k, a, b, t0, t0 + config.step_window(b - a), band.ramp_rate)
        for k, (a, b, t0) in enumerate(
            zip(wanted[:-1], wanted[1:], started[first], strict=True)
        )
    ]
    metrics = score_trial(
        column("time"),
        column("temperature"),
        steps,
        ScoreSpec.from_timing(config.timing),
    )
    if metrics.status == "invalid":
        raise ValueError("; ".join(s.problem for s in metrics.steps if s.problem))
    summary = metrics.summary()
    return {o: summary[o] for o in OBJECTIVES}


def load_previous(
    folders: Sequence[Path], config: TrialConfig, approved: Sequence[Gains]
) -> list[dict[str, float]]:
    """Candidates of earlier sessions in `config`'s direction, for the optimizer.

    Left out, with the reason logged: trials over another band or ramp rate or
    that cannot be scored, and gains outside today's search box. Old baselines
    are left out too, as is any candidate that used today's `approved` gains:
    this session's baseline measures those, and Ax refuses a baseline
    whose gains it already knows as a candidate.
    """
    direction = config.band.direction
    bounds = SEARCH_BOUNDS[direction]
    points = []
    for folder in folders:
        table = folder / f"results_{direction}.csv"
        if direction == "heating" and not table.exists():
            table = folder / "results.csv"  # sessions that only heated
        if not table.exists():
            log.info("%s: no %s trials", folder, direction)
            continue
        with table.open(newline="") as f:
            rows = list(csv.DictReader(f))
        used = 0
        for row in rows:
            if row["suggestion_id"] == "baseline":
                continue
            gains = {k: float(row[k]) for k in bounds}
            try:
                if row["status"] == "invalid":
                    raise ValueError("it was invalid")
                if any(
                    np.allclose(list(gains.values()), g.as_tuple()) for g in approved
                ):
                    raise ValueError("these are the approved gains")
                for k, (low, high) in bounds.items():
                    if not low <= gains[k] <= high:
                        raise ValueError(f"{k} is outside the search box")
                scores = rescore(folder / "samples" / f"{row['trial_id']}.csv", config)
            except (ValueError, OSError) as e:
                log.warning(
                    "Not using %s trial %s %s: %s",
                    direction,
                    row["trial_id"],
                    tuple(gains.values()),
                    e,
                )
                continue
            points.append({**gains, **scores})
            used += 1
        log.info("%s: using %d %s candidates", folder, used, direction)
    return points


def session_folder(name: str) -> Path:
    """An earlier session, by path or by its name in ~/pid_optimization."""
    for folder in (Path(name).expanduser(), OUTPUT / name):
        if any(folder.glob("results*.csv")):
            return folder.resolve()
    raise argparse.ArgumentTypeError(f"no results*.csv in {name!r}")


def make_tuning(
    cryostat: Cryostat,
    heating: TrialConfig,
    limits: OperatorLimits,
    out: Path,
    *,
    previous: Mapping[str, Sequence[Mapping[str, float]]] | None = None,
    resumed_from: Sequence[str] = (),
) -> RoundTripTuning:
    """Both directions, their optimizers already told of the `previous` trials."""

    def one(config: TrialConfig) -> BandTuning:
        direction = config.band.direction
        bounds = SEARCH_BOUNDS[direction]
        points = (previous or {}).get(direction, ())
        tuning = BandTuning.create(
            cryostat,
            config,
            limits,
            make_ax_optimizer(
                limits,
                OBJECTIVES,
                bounds=bounds,
                checkpoint_path=str(out / f"ax_{direction}.json"),
            ),
            objectives=OBJECTIVES,
            md={
                "operator": limits.approved_by,
                "unattended": True,
                "pid_session": out.name,
                "pid_direction": direction,
                "pid_search": {
                    "bounds": {k: list(v) for k, v in bounds.items()},
                    "objectives": list(OBJECTIVES),
                    "resumed_from": list(resumed_from),
                    "resumed_candidates": len(points),
                },
            },
        )
        if points:
            tuning.seed(points, approved_by=limits.approved_by)
        return tuning

    return RoundTripTuning(
        heating=one(heating),
        cooling=one(replace(heating, band=heating.band.reversed())),
    )


def connect_tiled(uri: str | None) -> Any:
    """The tiled client to write to. Fails here, before anything has moved."""
    from tiled.client import from_uri, simple

    if uri:
        return from_uri(uri)
    # Tiled keeps an SQLite file, which is unreliable on the NFS home, so the
    # default catalog goes on local disk.
    directory = Path("/var/tmp") / f"pid_optimization_{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    log.info("Tiled catalog: %s on this machine", directory)
    return simple(str(directory), quiet=True)


def start_tiled_writer(client: Any, out: Path) -> BufferingWrapper:
    """A callback that writes runs to tiled without ever holding up the plan.

    Writing happens in its own thread: a server that stops answering is retried
    for tens of seconds per document, and the plan must keep checking the
    temperature meanwhile. Runs that tiled refuses go to ``tiled_backup``.
    """
    from bluesky_tiled_plugins import TiledWriter

    backup = out / "tiled_backup"
    backup.mkdir()  # the writer does not make it
    return BufferingWrapper(TiledWriter(client, backup_directory=str(backup)))


def finish_writing(writer: BufferingWrapper, timeout: float = 300.0) -> None:
    """Wait for everything queued to be written, but not forever."""
    waiting = threading.Thread(target=writer.shutdown, daemon=True)
    waiting.start()
    waiting.join(timeout)
    if waiting.is_alive():
        log.error("Tiled is still not up to date after %g s; giving up", timeout)


def check_saved(client: Any, tuning: RoundTripTuning) -> None:
    """Log whether every completed trial, with its scores, is in tiled."""
    missing = []
    uids = [r.run_uid for t in tuning.tunings for r in t.acquisition.results]
    for uid in uids:
        try:
            run = client[uid]
            if not {"primary", "trial_scores", "step_scores"} <= set(run):
                missing.append(uid)
        except Exception as e:
            log.warning("Cannot read run %s back from tiled: %r", uid, e)
            missing.append(uid)
    if missing:
        log.error("Not complete in tiled: %s", ", ".join(missing))
    else:
        log.info("All %d completed trials are in tiled, with scores", len(uids))


def run(
    RE: RunEngine,
    tuning: RoundTripTuning,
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
    for t in tuning.tunings:
        t.acquisition.stop_requested = stop.is_set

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
    for t in tuning.tunings:
        log_summary(t)
    log.info("Results are in %s", out)
    return bool(finished)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m pdftools.profiles.pidoptimization",
        description="Unattended tuning of heating and cooling gains over one band.",
    )
    parser.add_argument("--start", type=float, default=START, help="K, the cold end")
    parser.add_argument("--stop", type=float, default=STOP, help="K, the hot end")
    parser.add_argument("--step", type=float, default=STEP, help="K, both ways")
    parser.add_argument(
        "--iterations", type=int, default=ITERATIONS, help="candidates per direction"
    )
    parser.add_argument(
        "--max-hours", type=float, default=MAX_HOURS, help="start no trial after this"
    )
    parser.add_argument(
        "--tiled",
        metavar="URI",
        help="tiled server to write to (key from TILED_API_KEY); default: local",
    )
    parser.add_argument(
        "--resume",
        metavar="SESSION",
        nargs="+",
        type=session_folder,
        default=[],
        help=f"earlier sessions to carry on from: folders, or names in {OUTPUT}",
    )
    parser.add_argument(
        "--check", action="store_true", help="read the setup, write nothing, and exit"
    )
    args = parser.parse_args(argv)
    if not args.start < args.stop or args.step <= 0:
        parser.error("--start must be below --stop, and --step positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = TrialConfig(
        band=BandSpec(args.start, args.stop, args.step, RAMP_RATE), timing=TIMING
    )
    limits = unattended_limits(
        OperatorLimits.from_mapping(yaml.safe_load(LIMITS_FILE.read_text())), config
    )

    out = OUTPUT / f"{datetime.now():%Y-%m-%d_%H%M%S}"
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

    for band in (config.band, config.band.reversed()):
        check_trial(
            replace(config, band=band),
            limits,
            cryostat_min_temp=cryostat.min_temp,
            cryostat_max_temp=cryostat.max_temp,
        )
    shortest = (
        TIMING.dwell + TIMING.start_dwell + TIMING.pre_roll + sum(config.step_windows())
    )
    log.info(
        "Heating %s K, then cooling %s K, at %g K/min",
        [config.band.start, *config.band.targets],
        [config.band.stop, *config.band.reversed().targets],
        config.band.ramp_rate,
    )
    log.info(
        "At least %.0f min per leg, %.1f h for a baseline and %d candidates each way",
        shortest / 60,
        2 * shortest * (args.iterations + 1) / 3600,
        args.iterations,
    )
    log.info("Search boxes %s", SEARCH_BOUNDS)
    log.info(
        "Stops above %g K, or %g K past a target",
        limits.max_temp,
        limits.overshoot_abort,
    )

    previous = {}
    if args.resume:
        for band in (config.band, config.band.reversed()):
            approved = [
                Gains(*cryostat.scheduled_pids(t, band.heating)) for t in band.targets
            ]
            previous[band.direction] = load_previous(
                args.resume, replace(config, band=band), approved
            )
        if not any(previous.values()):
            log.error("Nothing to resume from: no earlier candidate can be used")
            return 1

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

    client = connect_tiled(args.tiled)
    writer = start_tiled_writer(client, out)
    RE.subscribe(writer)

    tuning = make_tuning(
        cryostat,
        config,
        limits,
        out,
        previous=previous,
        resumed_from=[folder.name for folder in args.resume],
    )
    done = run(RE, tuning, out, iterations=args.iterations, max_hours=args.max_hours)
    finish_writing(writer)
    check_saved(client, tuning)
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
