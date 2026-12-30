"""Band-by-band PID gain tuning for a `Cryostat` (Lake Shore 336).

- `config`: what a trial does and the operator-approved limits.
- `scoring`: pure per-step and per-band metrics, Pareto front.
- `plans`: the bluesky plan that runs one set of gains over a band.
- `adapter`: bluesky-adaptive acquisition/evaluation and the Ax optimizer.
- `history`: import, check, segment and plot historical pvlog CSV files.
- `export`: proposed PID table updates for review (never installed).

See ``docs/pid_tuning.md`` for the commissioning workflow.
"""

from pdftools.pid_tuning.adapter import (
    BandEvaluation,
    BandTrialAcquisition,
    BandTuning,
    RoundTripTuning,
    TrialInvalid,
    make_ax_optimizer,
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
    TrialProgress,
    TrialResult,
    band_trial,
)
from pdftools.pid_tuning.scoring import DEFAULT_OBJECTIVES, ScoreSpec

__all__ = [
    "DEFAULT_OBJECTIVES",
    "BandEvaluation",
    "BandSpec",
    "BandTrialAcquisition",
    "BandTuning",
    "Gains",
    "OperatorLimits",
    "RoundTripTuning",
    "ScoreSpec",
    "TrialAborted",
    "TrialConfig",
    "TrialInvalid",
    "TrialProgress",
    "TrialResult",
    "TrialTiming",
    "band_trial",
    "make_ax_optimizer",
]
