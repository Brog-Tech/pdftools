"""Resuming the unattended profile from the files of earlier sessions."""

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path

import pytest

import pdftools.profiles.pidoptimization as profile
from pdftools.lakeshore import Cryostat
from pdftools.pid_tuning import BandSpec, Gains, TrialConfig
from test_pid_plans import LIMITS
from test_pid_plans import cryostat as cryostat  # noqa: F401  (fixture)

UP = TrialConfig(band=BandSpec(275, 295, 10, 6.0), timing=profile.TIMING)
DOWN = replace(UP, band=UP.band.reversed())
APPROVED = [Gains(26, 5, 3)]


def save_trial(
    folder: Path,
    name: str,
    gains: tuple[float, float, float],
    config: TrialConfig = UP,
    *,
    suggestion: object = 1,
    status: str = "ok",
    table: str | None = None,
    overshoot: float = 0.5,
) -> None:
    """A trial that follows the ramp, then overshoots by a decaying amount."""
    (folder / "samples").mkdir(parents=True, exist_ok=True)
    band = config.band
    path = folder / (table or f"results_{band.direction}.csv")
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["trial_id", "suggestion_id", "P", "I", "D", "status"])
        w.writerow([name, suggestion, *gains, status])
    sign = 1 if band.heating else -1
    with (folder / "samples" / f"{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["stream", "time", "temperature", "setpoint", "ramp"]
            + ["step_index", "step_target", "step_start"]
        )
        nan = math.nan
        w.writerow(
            ["pre_roll", 0, band.start, band.start, band.ramp_rate, -1, nan, nan]
        )
        t0, previous = 1.0, band.start
        for k, target in enumerate(band.targets):
            window = config.step_window(target - previous)
            ramp = band.ramp_time(target - previous)
            for s in range(int(window)):
                if s < ramp:
                    temp = previous + (target - previous) * s / ramp
                else:
                    temp = target + sign * overshoot * math.exp(-(s - ramp) / 20)
                w.writerow(
                    ["primary", t0 + s, temp, target, band.ramp_rate, k, target, t0]
                )
            t0, previous = t0 + window, target


def test_load_previous_scores_both_directions(tmp_path: Path):
    save_trial(tmp_path, "up", (30, 4, 10))
    save_trial(tmp_path, "down", (40, 6, 5), DOWN, overshoot=0.8)
    (up,) = profile.load_previous([tmp_path], UP, APPROVED)
    (down,) = profile.load_previous([tmp_path], DOWN, APPROVED)
    assert set(up) == {"P", "I", "D", *profile.OBJECTIVES}
    assert (up["P"], up["I"], up["D"]) == (30, 4, 10)
    assert up["overshoot_worst"] == pytest.approx(0.5, abs=0.01)
    # Past the target means below it on the way down.
    assert down["overshoot_worst"] == pytest.approx(0.8, abs=0.01)


def test_load_previous_uses_current_timing(tmp_path: Path):
    save_trial(tmp_path, "a", (30, 4, 10))
    tight = replace(UP, timing=replace(UP.timing, tolerance=0.1, start_tolerance=0.1))
    (loose,) = profile.load_previous([tmp_path], UP, APPROVED)
    (strict,) = profile.load_previous([tmp_path], tight, APPROVED)
    assert strict["settling_time_worst"] > loose["settling_time_worst"]
    # Observed for less time than is asked for now.
    longer = replace(UP, timing=replace(UP.timing, settle_window=600.0))
    assert profile.load_previous([tmp_path], longer, APPROVED) == []


def test_load_previous_leaves_out_what_does_not_fit(tmp_path: Path):
    old, new = tmp_path / "old", tmp_path / "new"
    save_trial(old, "good", (30, 4, 10), table="results.csv")
    save_trial(old, "base", (27, 5, 3), suggestion="baseline", table="results.csv")
    save_trial(new, "good2", (31, 4, 10))
    save_trial(new, "approved", (26, 5, 3))
    save_trial(new, "outside", (9, 4, 10))
    save_trial(new, "invalid", (32, 4, 10), status="invalid")
    save_trial(new, "lost", (33, 4, 10))
    (new / "samples" / "lost.csv").unlink()
    other = replace(UP, band=BandSpec(265, 285, 10, 6.0))
    save_trial(new, "band", (34, 4, 10), other)
    slow = replace(UP, band=BandSpec(275, 295, 10, 3.0))
    save_trial(new, "ramp", (35, 4, 10), slow)

    points = profile.load_previous([old, new], UP, APPROVED)
    assert [p["P"] for p in points] == [30, 31]
    # A session that only heated has nothing for cooling.
    assert profile.load_previous([old], DOWN, APPROVED) == []


def test_session_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    save_trial(tmp_path / "2026-01-01_000000", "a", (30, 4, 10))
    monkeypatch.setattr(profile, "OUTPUT", tmp_path)
    args = profile.parse_args(["--resume", "2026-01-01_000000"])
    assert args.resume == [tmp_path / "2026-01-01_000000"]
    with pytest.raises(argparse.ArgumentTypeError, match="no results"):
        profile.session_folder("missing")


@pytest.mark.filterwarnings(
    "ignore:add_tracking_metric is deprecated:DeprecationWarning"
)
async def test_previous_trials_reach_only_their_optimizer(
    tmp_path: Path,
    cryostat: Cryostat,  # noqa: F811
):
    pytest.importorskip("ax")
    save_trial(tmp_path, "a", (30, 4, 10))
    save_trial(tmp_path, "b", (30, 4, 10))  # same gains twice is allowed
    save_trial(tmp_path, "approved", (26, 5, 3))
    limits = replace(LIMITS, p=(1, 150), i=(1, 50), d=(0, 30))
    points = profile.load_previous([tmp_path], UP, APPROVED)
    trip = profile.make_tuning(
        cryostat,
        UP,
        limits,
        tmp_path,
        previous={"heating": points},
        resumed_from=["earlier"],
    )

    def completed(tuning):
        return len(tuning.optimizer.ax_client._experiment.trials)

    assert (completed(trip.heating), completed(trip.cooling)) == (2, 0)
    assert trip.heating.acquisition.md["pid_search"]["resumed_candidates"] == 2
    # The new baseline is accepted although an old candidate had its gains.
    trip.heating.optimizer.ingest(
        [
            {
                "_id": "baseline",
                **dict(zip("PID", APPROVED[0].as_tuple(), strict=True)),
                **{o: points[0][o] for o in profile.OBJECTIVES},
            }
        ]
    )
    assert completed(trip.heating) == 3
