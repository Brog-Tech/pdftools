"""Bluesky-adaptive glue: band trials as acquisitions, scores as outcomes.

bluesky-adaptive (the successor of BLoP) runs the loop with its own plans
(`bluesky_adaptive.plans.optimize`, ``sample_suggestions``):

- `BandTrialAcquisition` is its *acquisition plan*. For each suggestion it
  runs one `band_trial` (one bluesky run) and returns the `TrialResult`
  objects as the acquisition "uid". bluesky-adaptive allows any uid type, and
  passing the results themselves means each suggestion is scored from the run
  it produced, matched by suggestion ``_id``.
- `BandEvaluation` is its *evaluation function*. It scores each result and
  returns the objectives as separate outcomes (no weighted sum).
- `make_ax_optimizer` builds bluesky-adaptive's `AxOptimizer` for
  multi-objective Bayesian optimization over P, I and D, bounded by the
  operator limits.

The gains are not bluesky actuators here: they are written inside the trial,
after the reset, so the optimizer never moves them outside a trial.

An invalid trial (bad data, gains changed, setup changed) raises
`TrialInvalid`; bluesky-adaptive then marks the suggestion failed and stops.
An aborted trial (`TrialAborted`) does the same. Unsettled steps are not
failures: they are scored with the full window as settling time and counted
in ``n_unsettled``.
"""

import logging
import math
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import bluesky.plan_stubs as bps
from bluesky.utils import FailedStatus, MsgGenerator

from pdftools.lakeshore import Cryostat
from pdftools.pid_tuning.config import Gains, OperatorLimits, TrialConfig
from pdftools.pid_tuning.plans import (
    TrialAborted,
    TrialProgress,
    TrialResult,
    TrialScores,
    band_trial,
)
from pdftools.pid_tuning.scoring import (
    DEFAULT_OBJECTIVES,
    ScoreSpec,
    TrialMetrics,
    pareto_front,
)

ID_KEY = "_id"  # bluesky_adaptive.protocols.ID_KEY
PARAMETERS = ("P", "I", "D")
BASELINE_ID = "baseline"

# Aborts that end an unattended run: something other than one candidate is wrong,
# or a stop was requested.
STOP_KINDS = ("safety", "conditions", "stopped")

logger = logging.getLogger(__name__)


class TrialInvalid(RuntimeError):
    """A trial finished but its data cannot be scored."""


class TrialBatch(tuple[TrialResult, ...]):
    """The acquisition "uid": the results of one batch of trials.

    bluesky-adaptive records ``repr(uid)`` in the optimizer's run, so this
    names the trial runs rather than dumping their samples.
    """

    def __repr__(self) -> str:
        return f"TrialBatch(run_uids={[r.run_uid for r in self]!r})"


def gains_from_suggestion(suggestion: Mapping[str, Any]) -> Gains:
    """The gains to run for a suggestion, rounded to what the controller keeps.

    The optimizer still files the score under its unrounded suggestion, which
    is at most 0.05 away.
    """
    return Gains(*(float(suggestion[k]) for k in PARAMETERS)).rounded()


@dataclass
class TrialRecord:
    """One scored trial, kept for reporting and export."""

    trial_id: str
    run_uid: str
    suggestion_id: Hashable | None
    gains: Gains | None
    metrics: TrialMetrics
    summary: dict[str, float]
    direction: str = ""

    @property
    def is_baseline(self) -> bool:
        return self.gains is None or self.suggestion_id == BASELINE_ID

    def row(self) -> dict[str, Any]:
        g = self.gains.as_tuple() if self.gains else (math.nan,) * 3
        return {
            "trial_id": self.trial_id,
            "run_uid": self.run_uid,
            "suggestion_id": self.suggestion_id,
            "P": g[0],
            "I": g[1],
            "D": g[2],
            "direction": self.direction,
            "status": self.metrics.status,
            **self.summary,
        }


@dataclass
class BandTrialAcquisition:
    """bluesky-adaptive acquisition plan that runs one band trial per suggestion.

    The heater and sensor setup read before the first trial becomes the
    reference; later trials are refused if it differs.
    """

    cryostat: Cryostat
    config: TrialConfig
    limits: OperatorLimits
    md: Mapping[str, Any] = field(default_factory=dict)
    reference_conditions: dict[str, Any] | None = None
    results: list[TrialResult] = field(default_factory=list)
    stop_requested: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        self.progress = TrialProgress(name=f"{self.cryostat.name}-pid_trial")
        self.scores = TrialScores(name=f"{self.cryostat.name}-pid_score")

    def run(
        self, gains: Gains | None, suggestion_id: Hashable | None
    ) -> MsgGenerator[TrialResult]:
        result = yield from band_trial(
            self.cryostat,
            self.config,
            self.limits,
            gains,
            suggestion_id=suggestion_id,
            expected_conditions=self.reference_conditions,
            progress=self.progress,
            scores=self.scores,
            md=self.md,
            stop_requested=self.stop_requested,
        )
        if self.reference_conditions is None:
            self.reference_conditions = dict(result.conditions)
        self.results.append(result)
        return result

    def __call__(
        self,
        suggestions: Sequence[Mapping],
        actuators: Sequence[Any],
        sensors: Sequence[Any] | None = None,
        md: Mapping[str, Any] | None = None,
    ) -> MsgGenerator[TrialBatch]:
        out = []
        for suggestion in suggestions:
            result = yield from self.run(
                gains_from_suggestion(suggestion), suggestion.get(ID_KEY)
            )
            out.append(result)
        return TrialBatch(out)


@dataclass
class BandEvaluation:
    """bluesky-adaptive evaluation function: score results into outcomes."""

    objectives: Sequence[str] = DEFAULT_OBJECTIVES
    spec: ScoreSpec | None = None
    records: list[TrialRecord] = field(default_factory=list)

    def record(self, result: TrialResult) -> TrialRecord:
        metrics = result.score(self.spec)
        rec = TrialRecord(
            trial_id=result.trial_id,
            run_uid=result.run_uid,
            suggestion_id=result.suggestion_id,
            gains=result.gains,
            metrics=metrics,
            summary=metrics.summary(),
            direction=result.config.band.direction,
        )
        self.records.append(rec)
        return rec

    def __call__(
        self, uid: Sequence[TrialResult], suggestions: Sequence[Mapping]
    ) -> list[dict[str, Any]]:
        by_id = {r.suggestion_id: r for r in uid}
        outcomes = []
        for suggestion in suggestions:
            sid = suggestion[ID_KEY]
            result = by_id.get(sid)
            if result is None:
                raise TrialInvalid(f"No trial ran for suggestion {sid!r}")
            gains = gains_from_suggestion(suggestion)
            if result.gains != gains:
                raise TrialInvalid(
                    f"Trial {result.trial_id} ran {result.gains}, "
                    f"suggestion {sid!r} asked for {gains}"
                )
            rec = self.record(result)
            if rec.metrics.status == "invalid":
                raise TrialInvalid(
                    f"Trial {result.trial_id} (run {result.run_uid}) cannot be "
                    f"scored: {_reasons(rec.metrics)}"
                )
            outcomes.append(
                {ID_KEY: sid, **{o: rec.summary[o] for o in self.objectives}}
            )
        return outcomes

    def pareto(self, include_baseline: bool = True) -> list[TrialRecord]:
        """Records on the Pareto front of the objectives (minimized)."""
        recs = [
            r
            for r in self.records
            if r.metrics.status != "invalid" and (include_baseline or not r.is_baseline)
        ]
        return [
            recs[i] for i in pareto_front([r.summary for r in recs], self.objectives)
        ]


def _reasons(metrics: TrialMetrics) -> str:
    reasons = list(metrics.problems)
    reasons += [f"step {s.index}: {s.problem}" for s in metrics.steps if not s.valid]
    return "; ".join(reasons) or "no steps"


def make_ax_optimizer(
    limits: OperatorLimits,
    objectives: Sequence[str] = DEFAULT_OBJECTIVES,
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    thresholds: Mapping[str, float] | None = None,
    checkpoint_path: str | None = None,
    **kwargs: Any,
) -> Any:
    """Build bluesky-adaptive's `AxOptimizer` over P, I, D.

    Search bounds default to the operator limits and may only be narrowed.
    P and I are searched on a log scale; D linearly (it may be 0). Every
    objective is minimized, giving a multi-objective (Pareto) problem.

    `thresholds` gives, per objective, the worst value still worth having
    (e.g. ``{"overshoot_worst": 2.0, "settling_time_worst": 900}``). Ax uses
    them as the reference point of the Pareto front; without them it infers
    one from the data and warns.

    Needs the ``tuning`` extra: ``pip install 'pdftools[tuning]'``.
    """
    try:
        from bluesky_adaptive.ax import AxOptimizer, Objective, RangeDOF
        from bluesky_adaptive.ax.objective import to_ax_objective_str
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Ax-based tuning needs the 'tuning' extra: pip install 'pdftools[tuning]'"
        ) from e

    allowed = {"P": limits.p, "I": limits.i, "D": limits.d}
    bounds = dict(bounds or allowed)
    dofs = []
    for name in PARAMETERS:
        lo, hi = bounds[name]
        a_lo, a_hi = allowed[name]
        if lo < a_lo or hi > a_hi:
            raise ValueError(
                f"{name} search bounds [{lo}, {hi}] exceed the approved "
                f"[{a_lo}, {a_hi}]"
            )
        dofs.append(
            RangeDOF(
                name=name,
                bounds=(lo, hi),
                parameter_type="float",
                scaling="log" if name != "D" and lo > 0 else "linear",
            )
        )
    unknown = set(thresholds or {}) - set(objectives)
    if unknown:
        raise ValueError(f"Thresholds for unknown objectives: {sorted(unknown)}")
    return AxOptimizer(
        parameters=[d.to_ax_parameter_config() for d in dofs],
        outcome_constraints=[
            f"{k} <= {float(v)}" for k, v in (thresholds or {}).items()
        ]
        or None,
        objective=to_ax_objective_str(
            [Objective(name=o, minimize=True) for o in objectives]
        ),
        checkpoint_path=checkpoint_path,
        **kwargs,
    )


@dataclass
class BandTuning:
    """One band's optimization: acquisition, evaluation and an optimizer.

    `optimizer` is anything implementing bluesky-adaptive's ``Optimizer``
    protocol, normally from `make_ax_optimizer`.

    Typical session (see docs/pid_tuning.md)::

        tuning = BandTuning.create(cryostat, config, limits, make_ax_optimizer(limits))
        RE(tuning.baseline())                    # approved schedule, for reference
        RE(tuning.try_gains(60, 10, 1))          # one operator-chosen candidate
        RE(tuning.optimize(iterations=5))        # Bayesian optimization
        tuning.pareto()                          # trade-offs, for review
    """

    acquisition: BandTrialAcquisition
    evaluation: BandEvaluation
    optimizer: Any
    baseline_record: TrialRecord | None = None

    @classmethod
    def create(
        cls,
        cryostat: Cryostat,
        config: TrialConfig,
        limits: OperatorLimits,
        optimizer: Any,
        *,
        objectives: Sequence[str] = DEFAULT_OBJECTIVES,
        md: Mapping[str, Any] | None = None,
    ) -> "BandTuning":
        return cls(
            acquisition=BandTrialAcquisition(
                cryostat, config, limits, md=dict(md or {})
            ),
            evaluation=BandEvaluation(objectives=objectives),
            optimizer=optimizer,
        )

    @property
    def config(self) -> TrialConfig:
        return self.acquisition.config

    def problem(self) -> Any:
        from bluesky_adaptive.protocols import OptimizationProblem

        return OptimizationProblem(
            optimizer=self.optimizer,
            actuators=[],
            sensors=[],
            evaluation_function=self.evaluation,
            acquisition_plan=self.acquisition,
        )

    def baseline(self) -> MsgGenerator[TrialRecord]:
        """Run the band with the approved schedule and record it.

        If the schedule uses one set of gains across the band and they are
        inside the search bounds, the result is also given to the optimizer
        as its baseline (``_id="baseline"``). Otherwise it is kept for
        comparison only.
        """
        result = yield from self.acquisition.run(None, BASELINE_ID)
        rec = self.evaluation.record(result)
        self.baseline_record = rec
        if rec.metrics.status == "invalid":
            raise TrialInvalid(f"Baseline cannot be scored: {_reasons(rec.metrics)}")
        unique = set(result.expected_gains)
        if len(unique) == 1:
            (gains,) = unique
            rec.gains = gains
            if _within(gains, self.acquisition.limits):
                self.optimizer.ingest(
                    [
                        {
                            ID_KEY: BASELINE_ID,
                            **dict(zip(PARAMETERS, gains.as_tuple(), strict=True)),
                            **{o: rec.summary[o] for o in self.evaluation.objectives},
                        }
                    ]
                )
        return rec

    def try_gains(self, p: float, i: float, d: float) -> MsgGenerator[Any]:
        """Run one operator-chosen candidate through the optimizer's books."""
        from bluesky_adaptive.plans import sample_suggestions

        return (
            yield from sample_suggestions(
                self.problem(),
                [dict(zip(PARAMETERS, Gains(p, i, d).as_tuple(), strict=True))],
            )
        )

    def optimize(self, iterations: int = 1) -> MsgGenerator[None]:
        """bluesky-adaptive's ``optimize`` with one trial per iteration."""
        from bluesky_adaptive.plans import optimize

        return (yield from optimize(self.problem(), iterations=iterations, n_points=1))

    def seed(self, points: Sequence[Mapping[str, float]], *, approved_by: str) -> None:
        """Give comparable historical trials to the optimizer.

        `points` come from `pdftools.pid_tuning.history.seed_points`.
        `approved_by` names who confirmed the data are comparable; there is
        no automatic seeding.
        """
        if not approved_by.strip():
            raise ValueError("Seeding from history needs an approving operator")
        for point in points:
            if ID_KEY in point:
                raise ValueError("Historical points must not carry an _id")
            gains = gains_from_suggestion(point)
            if not _within(gains, self.acquisition.limits):
                raise ValueError(f"Historical gains {gains} are outside the limits")
        self.optimizer.ingest(
            [{**p, **{k: float(p[k]) for k in PARAMETERS}} for p in points]
        )

    def pareto(self) -> list[TrialRecord]:
        return self.evaluation.pareto()


@dataclass
class RoundTripTuning:
    """Heating and cooling gains tuned separately over the same band.

    The cryostat goes up the band with heating gains under test and back down
    with cooling gains under test, so the way back is a trial too rather than
    one long move. Each direction has its own optimizer, baseline and results;
    neither sees the other's.
    """

    heating: BandTuning
    cooling: BandTuning

    def __post_init__(self) -> None:
        up, down = self.heating.config.band, self.cooling.config.band
        if not up.heating or down != up.reversed():
            raise ValueError("cooling must cover the heating band in reverse")
        if self.heating.optimizer is self.cooling.optimizer:
            raise ValueError("heating and cooling need separate optimizers")

    @property
    def tunings(self) -> tuple[BandTuning, BandTuning]:
        return (self.heating, self.cooling)

    def optimize_unattended(
        self,
        iterations: int,
        *,
        max_duration: float = math.inf,
        max_consecutive_failures: int = 3,
        retry_delay: float = 60.0,
        after_trial: Callable[[], None] | None = None,
    ) -> MsgGenerator[str]:
        """A baseline and `iterations` scored candidates in each direction.

        The directions alternate, starting with heating. One bad trial does
        not end the run. If it was aborted, `band_trial` has sent the cryostat
        back to where that leg starts, with approved gains, so the same
        direction is tried again after `retry_delay` seconds with the next
        candidate. Failed candidates do not count towards `iterations`.

        The run does end early, re-raising the error, on a safety abort, a
        heater or sensor setup that is wrong or has changed, any unexpected
        error, or `max_consecutive_failures` failures in a row.

        No trial is started once `max_duration` seconds have passed.
        `after_trial` is called after every trial, failed or not, e.g. to save
        results; an error in it is logged and does not stop the run.

        Returns why it finished.
        """
        from bluesky_adaptive.plans import optimize_step

        start = time.time()
        failures = 0
        done = {"heating": 0, "cooling": 0}
        tuning = self.heating

        def progress() -> str:
            return (
                f"{done['heating']} heating and {done['cooling']} cooling "
                f"candidates of {iterations} each"
            )

        while min(done.values()) < iterations or not all(
            _has_baseline(t) for t in self.tunings
        ):
            acquisition = tuning.acquisition
            direction = tuning.config.band.direction
            if acquisition.stop_requested is not None and acquisition.stop_requested():
                return f"stop requested after {progress()}"
            if time.time() - start >= max_duration:
                return f"time limit reached after {progress()}"
            is_baseline = not _has_baseline(tuning)
            label = f"{direction} " + (
                "baseline"
                if is_baseline
                else f"candidate {done[direction] + 1}/{iterations}"
            )
            logger.info("%s: starting", label)
            travelled = len(acquisition.results)
            try:
                if is_baseline:
                    yield from tuning.baseline()
                else:
                    yield from optimize_step(tuning.problem(), 1)
            except (TrialAborted, TrialInvalid, FailedStatus, TimeoutError) as e:
                failures += 1
                logger.warning("%s: failed (%d in a row): %r", label, failures, e)
                stop = isinstance(e, TrialAborted) and e.kind in STOP_KINDS
                if stop or failures >= max_consecutive_failures:
                    raise
                yield from bps.sleep(retry_delay)
            else:
                failures = 0
                if not is_baseline:
                    done[direction] += 1
                logger.info("%s: done", label)
            if after_trial is not None:
                try:
                    after_trial()
                except Exception:
                    logger.exception("Saving results failed; carrying on")
            # Both directions must run with the same heater and sensor setup.
            for t in self.tunings:
                if t.acquisition.reference_conditions is None:
                    t.acquisition.reference_conditions = (
                        acquisition.reference_conditions
                    )
            # A leg that was completed, scored or not, ends where the other starts.
            if len(acquisition.results) > travelled:
                tuning = self.cooling if tuning is self.heating else self.heating
        return f"all trials run: {progress()}"


def _has_baseline(tuning: BandTuning) -> bool:
    rec = tuning.baseline_record
    return rec is not None and rec.metrics.status != "invalid"


def _within(gains: Gains, limits: OperatorLimits) -> bool:
    return all(
        lo <= v <= hi
        for v, (lo, hi) in zip(
            gains.as_tuple(), (limits.p, limits.i, limits.d), strict=True
        )
    )
