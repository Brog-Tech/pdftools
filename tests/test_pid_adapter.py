import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import count

import pytest
from bluesky.run_engine import RunEngine
from bluesky_adaptive.protocols import (
    CanRegisterSuggestions,
    Optimizer,
    TrialFaultAware,
)
from ophyd_async.core import callback_on_mock_put, set_mock_value

from pdftools.lakeshore import Cryostat
from pdftools.pid_tuning.adapter import (
    BandEvaluation,
    BandTuning,
    TrialBatch,
    TrialInvalid,
    make_ax_optimizer,
)
from pdftools.pid_tuning.config import Gains
from pdftools.pid_tuning.plans import TrialAborted, band_trial
from pdftools.pid_tuning.scoring import DEFAULT_OBJECTIVES
from test_pid_plans import CANDIDATE, HEATING, LIMITS, run
from test_pid_plans import cryostat as cryostat  # noqa: F401  (fixture)


class ListOptimizer(Optimizer, CanRegisterSuggestions, TrialFaultAware):
    """Deterministic stand-in for AxOptimizer: suggests from a fixed list."""

    def __init__(self, points: Sequence[tuple[float, float, float]]):
        self._points = list(points)
        self._ids = count()
        self.ingested: list[Mapping] = []
        self.failed: list[Mapping] = []

    def suggest(self, num_points: int | None = None) -> list[dict]:
        out = []
        for _ in range(num_points or 1):
            p, i, d = self._points.pop(0)
            out.append({"_id": next(self._ids), "P": p, "I": i, "D": d})
        return out

    def register_suggestions(self, suggestions: Sequence[Mapping]) -> list[dict]:
        return [{"_id": next(self._ids), **s} for s in suggestions]

    def register_failures(self, suggestions: Sequence[Mapping]) -> None:
        self.failed.extend(suggestions)

    def ingest(self, points: Sequence[Mapping]) -> None:
        self.ingested.extend(points)

    def get_best_points(self) -> list:
        return []


def make_tuning(cryostat: Cryostat, points=()) -> BandTuning:
    return BandTuning.create(cryostat, HEATING, LIMITS, ListOptimizer(points))


async def test_optimize_scores_each_candidate_against_its_own_run(
    RE: RunEngine, cryostat: Cryostat
):
    docs = defaultdict(list)
    RE.subscribe(lambda name, doc: docs[name].append(doc))
    tuning = make_tuning(cryostat, [(40, 8, 2), (60, 10, 1)])

    RE(tuning.optimize(iterations=2))

    opt = tuning.optimizer
    assert [p["_id"] for p in opt.ingested] == [0, 1]
    for point in opt.ingested:
        assert set(point) == {"_id", *DEFAULT_OBJECTIVES}
    records = tuning.evaluation.records
    assert [r.gains for r in records] == [Gains(40, 8, 2), Gains(60, 10, 1)]
    # Each record names the trial run whose start doc carries the same gains.
    starts = {d["uid"]: d for d in docs["start"]}
    for rec in records:
        meta = starts[rec.run_uid]["pid_tuning"]
        assert rec.gains is not None
        assert meta["gains"] == list(rec.gains.as_tuple())
        assert meta["suggestion_id"] == str(rec.suggestion_id)
    # The optimizer's own run is separate and references the trial runs.
    plan_names = [d["plan_name"] for d in docs["start"]]
    assert plan_names.count("pid_band_trial") == 2 and "optimize" in plan_names
    assert all(d["exit_status"] == "success" for d in docs["stop"])


async def test_baseline_is_given_to_optimizer(RE: RunEngine, cryostat: Cryostat):
    tuning = make_tuning(cryostat)
    rec = run(RE, tuning.baseline()).plan_result
    assert rec.is_baseline and rec.metrics.status == "ok"
    (point,) = tuning.optimizer.ingested
    assert point["_id"] == "baseline"
    assert (point["P"], point["I"], point["D"]) == cryostat.scheduled_pids(105, True)


async def test_try_gains_runs_operator_candidate(RE: RunEngine, cryostat: Cryostat):
    tuning = make_tuning(cryostat)
    RE(tuning.try_gains(40, 8, 2))
    assert tuning.evaluation.records[0].gains == CANDIDATE
    assert tuning.optimizer.ingested[0]["_id"] == 0


async def test_controller_that_truncates_gains(RE: RunEngine, cryostat: Cryostat):
    loop = cryostat.loop
    for sig in (loop.p, loop.i, loop.d):
        callback_on_mock_put(
            sig, lambda v, sig=sig: set_mock_value(sig, math.floor(v * 10) / 10)
        )
    tuning = make_tuning(cryostat, [(8.640896, 2.971252, 15.841875)])
    RE(tuning.optimize(iterations=1))
    (rec,) = tuning.evaluation.records
    assert rec.gains == Gains(8.6, 3.0, 15.8) and rec.metrics.status == "ok"
    # An unrounded table entry or candidate still reads back as itself.
    assert (
        run(
            RE, band_trial(cryostat, HEATING, LIMITS, Gains(8.64, 2.9713, 15.84))
        ).plan_result.problems()
        == []
    )
    assert await loop.i.get_value() != 2.9713


async def test_aborted_trial_is_registered_as_failure(
    RE: RunEngine, cryostat: Cryostat
):
    callback_on_mock_put(
        cryostat.loop.sp,
        lambda v: set_mock_value(cryostat.loop_input.temp, v + (8 if v == 105 else 0)),
    )
    tuning = make_tuning(cryostat, [(40, 8, 2)])
    with pytest.raises(TrialAborted):
        RE(tuning.optimize(iterations=1))
    assert [s["_id"] for s in tuning.optimizer.failed] == [0]
    assert tuning.optimizer.ingested == []
    assert await cryostat.auto_pid.get_value() is True


async def test_invalid_trial_is_registered_as_failure(
    RE: RunEngine, cryostat: Cryostat
):
    def meddle(value: float) -> None:
        set_mock_value(cryostat.loop_input.temp, value)
        if value == 110:
            set_mock_value(cryostat.loop.p, 99.0)

    callback_on_mock_put(cryostat.loop.sp, meddle)
    tuning = make_tuning(cryostat, [(40, 8, 2)])
    with pytest.raises(TrialInvalid, match="gains read"):
        RE(tuning.optimize(iterations=1))
    assert [s["_id"] for s in tuning.optimizer.failed] == [0]
    assert tuning.evaluation.records[0].metrics.status == "invalid"


async def test_evaluation_refuses_mismatched_results(RE: RunEngine, cryostat: Cryostat):
    tuning = make_tuning(cryostat, [(40, 8, 2)])
    RE(tuning.optimize(iterations=1))
    result = tuning.acquisition.results[0]
    evaluation = BandEvaluation()
    with pytest.raises(TrialInvalid, match="asked for"):
        evaluation(TrialBatch([result]), [{"_id": 0, "P": 41, "I": 8, "D": 2}])
    with pytest.raises(TrialInvalid, match="No trial ran"):
        evaluation(TrialBatch([result]), [{"_id": 7, "P": 40, "I": 8, "D": 2}])
    assert "run_uids" in repr(TrialBatch([result]))
    assert "samples" not in repr(result)


async def test_conditions_locked_to_first_trial(RE: RunEngine, cryostat: Cryostat):
    tuning = make_tuning(cryostat, [(40, 8, 2), (60, 10, 1)])
    RE(tuning.optimize(iterations=1))
    set_mock_value(cryostat.loop.maxi, 1.5)
    with pytest.raises(TrialAborted, match="earlier trials"):
        RE(tuning.optimize(iterations=1))


async def test_seed_requires_approval(cryostat: Cryostat):
    tuning = make_tuning(cryostat)
    point = {"P": 50, "I": 10, "D": 1, **dict.fromkeys(DEFAULT_OBJECTIVES, 1.0)}
    with pytest.raises(ValueError, match="approving"):
        tuning.seed([point], approved_by="")
    with pytest.raises(ValueError, match="outside"):
        tuning.seed([point | {"P": 500}], approved_by="op")
    tuning.seed([point], approved_by="op")
    assert tuning.optimizer.ingested == [point]


async def test_pareto_keeps_trade_offs(RE: RunEngine, cryostat: Cryostat):
    tuning = make_tuning(cryostat, [(40, 8, 2), (60, 10, 1)])
    RE(tuning.optimize(iterations=2))
    front = tuning.pareto()
    assert front and all(r.metrics.status != "invalid" for r in front)


# Ax 1.3 warns about its own internal use of add_tracking_metric.
ax_warnings = pytest.mark.filterwarnings(
    "ignore:add_tracking_metric is deprecated:DeprecationWarning"
)
THRESHOLDS = {
    "overshoot_worst": 5.0,
    "settling_time_worst": 10.0,
    "iae_total": 10.0,
    "steady_offset_worst": 1.0,
    "steady_std_worst": 1.0,
}


@ax_warnings
def test_ax_optimizer_bounds():
    pytest.importorskip("ax")
    opt = make_ax_optimizer(LIMITS)
    (s,) = opt.suggest(1)
    assert LIMITS.p[0] <= s["P"] <= LIMITS.p[1]
    assert LIMITS.d[0] <= s["D"] <= LIMITS.d[1]
    with pytest.raises(ValueError, match="unknown objectives"):
        make_ax_optimizer(LIMITS, thresholds={"speed": 1})
    with pytest.raises(ValueError, match="exceed the approved"):
        make_ax_optimizer(LIMITS, bounds={"P": (1, 500), "I": (1, 10), "D": (0, 1)})


@ax_warnings
# Every mock trial settles instantly, so all outcomes are equal.
@pytest.mark.filterwarnings("ignore:Data .* is not standardized")
async def test_ax_end_to_end(RE: RunEngine, cryostat: Cryostat):
    pytest.importorskip("ax")
    optimizer = make_ax_optimizer(LIMITS, thresholds=THRESHOLDS)
    tuning = BandTuning.create(cryostat, HEATING, LIMITS, optimizer)
    run(RE, tuning.baseline())
    RE(tuning.try_gains(40, 8, 2))  # ints, as an operator would type them
    RE(tuning.optimize(iterations=2))
    records = tuning.evaluation.records
    assert len(records) == 4 and records[0].is_baseline
    trials = tuning.optimizer.ax_client._experiment.trials
    assert sum(t.status.is_completed for t in trials.values()) == 4
    assert tuning.optimizer.get_best_points()


def hold_drifts(cryostat: Cryostat, bad_p: float) -> None:
    """The temperature drifts off as soon as a P gain of `bad_p` is written."""
    callback_on_mock_put(
        cryostat.loop.p,
        lambda v: (
            set_mock_value(cryostat.loop_input.temp, 102.0) if v == bad_p else None
        ),
    )


async def test_unattended_skips_a_bad_candidate(RE: RunEngine, cryostat: Cryostat):
    hold_drifts(cryostat, 41)
    tuning = make_tuning(cryostat, [(40, 8, 2), (41, 8, 2), (42, 8, 2)])
    saved = []
    plan = tuning.optimize_unattended(
        3, retry_delay=0, after_trial=lambda: saved.append(len(tuning.optimizer.failed))
    )
    assert run(RE, plan).plan_result == "all 3 candidates run"
    assert [r.gains.p for r in tuning.evaluation.records if r.gains][1:] == [40, 42]
    assert [s["P"] for s in tuning.optimizer.failed] == [41]
    assert saved == [0, 0, 1, 1]
    assert await cryostat.auto_pid.get_value() is True


async def test_unattended_stops_after_repeated_failures(
    RE: RunEngine, cryostat: Cryostat
):
    hold_drifts(cryostat, 41)
    tuning = make_tuning(cryostat, [(41, 8, 2)] * 5)
    with pytest.raises(TrialAborted, match="initial_condition"):
        RE(tuning.optimize_unattended(5, retry_delay=0, max_consecutive_failures=2))
    assert len(tuning.optimizer.failed) == 2


async def test_unattended_stops_at_once_on_safety(RE: RunEngine, cryostat: Cryostat):
    tuning = make_tuning(cryostat, [(40, 8, 2)] * 5)
    RE(tuning.baseline())
    callback_on_mock_put(
        cryostat.loop.sp,
        lambda v: set_mock_value(cryostat.loop_input.temp, v + (8 if v == 105 else 0)),
    )
    with pytest.raises(TrialAborted, match="safety"):
        RE(tuning.optimize_unattended(5, retry_delay=0))
    assert len(tuning.optimizer.failed) == 1


async def test_unattended_time_limit_and_save_error(RE: RunEngine, cryostat: Cryostat):
    def broken_save() -> None:
        raise OSError("disk full")

    tuning = make_tuning(cryostat, [(40, 8, 2)] * 5)
    plan = tuning.optimize_unattended(5, max_duration=0.5, after_trial=broken_save)
    assert "time limit reached after 0" in run(RE, plan).plan_result
    assert tuning.baseline_record is not None
