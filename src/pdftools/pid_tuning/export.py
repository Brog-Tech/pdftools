"""Turn a chosen trial into a *proposed* PID table update, for review.

Nothing here changes a `Cryostat` or the controller. The output is a JSON
file and a text summary for whoever maintains the profile to read, check
against the runs it cites, and copy in by hand if they agree.
"""

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pdftools.lakeshore import PIDTable, lookup_pids
from pdftools.pid_tuning.adapter import TrialRecord
from pdftools.pid_tuning.config import BandSpec, Gains

# The top target of a band is a tested point; the new segment ends just above
# it so that target uses the new gains (a target equal to a threshold uses the
# entry above).
TOP_MARGIN = 0.001


def band_segment(band: BandSpec) -> tuple[float, float]:
    """Target range ``[low, high)`` a band's gains are proposed for."""
    targets = band.targets
    return (min(targets), max(targets) + TOP_MARGIN)


def replace_segment(
    table: PIDTable, low: float, high: float, gains: Gains
) -> tuple[tuple[float, ...], tuple[tuple[float, float, float], ...]]:
    """Return `table` with `gains` for targets in ``[low, high)``.

    Targets outside that range get exactly what `table` gave them before.
    Neighbouring segments with equal gains are merged.
    """
    if not low < high:
        raise ValueError("low must be below high")
    thresholds = sorted({*table[0], low, high})
    reps = (
        [thresholds[0] - 1.0]
        + [(a + b) / 2 for a, b in zip(thresholds[:-1], thresholds[1:], strict=True)]
        + [thresholds[-1] + 1.0]
    )
    pids = [
        gains.as_tuple() if low <= r < high else lookup_pids(table, r) for r in reps
    ]
    new_thr: list[float] = []
    new_pids = [pids[0]]
    for thr, pid in zip(thresholds, pids[1:], strict=True):
        if pid != new_pids[-1]:
            new_thr.append(thr)
            new_pids.append(pid)
    return tuple(new_thr), tuple(new_pids)


def _table(table: PIDTable) -> dict[str, list]:
    return {"thresholds": list(table[0]), "pids": [list(p) for p in table[1]]}


def _finite(summary: dict[str, float]) -> dict[str, float | None]:
    return {k: (v if math.isfinite(v) else None) for k, v in summary.items()}


def build_proposal(
    band: BandSpec,
    chosen: TrialRecord,
    current_table: PIDTable,
    *,
    baseline: TrialRecord | None = None,
    pareto: Sequence[TrialRecord] = (),
    objectives: Sequence[str] = (),
    segment: tuple[float, float] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Describe the proposed change and the evidence for it.

    `current_table` is the cryostat's table for the band's direction
    (``cryostat.heating_pids`` or ``cryostat.cooling_pids``).
    """
    if chosen.gains is None:
        raise ValueError("The chosen trial has no single set of gains")
    if chosen.metrics.status == "invalid":
        raise ValueError("Cannot propose gains from an invalid trial")
    low, high = segment or band_segment(band)
    proposed = replace_segment(current_table, low, high, chosen.gains)
    uncovered = [t for t in band.targets if not low <= t < high]

    def rec(r: TrialRecord) -> dict[str, Any]:
        return {
            "trial_id": r.trial_id,
            "run_uid": r.run_uid,
            "gains": None if r.gains is None else list(r.gains.as_tuple()),
            "status": r.metrics.status,
            "summary": _finite(r.summary),
        }

    return {
        "kind": "pdftools PID table proposal",
        "status": "PROPOSAL - not installed; review before copying into a profile",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "table": f"{band.direction}_pids",
        "band": {
            "start": band.start,
            "stop": band.stop,
            "step": band.step,
            "ramp_rate": band.ramp_rate,
            "targets": list(band.targets),
        },
        "segment": [low, high],
        "targets_not_covered": uncovered,
        "objectives": list(objectives),
        "chosen": rec(chosen),
        "baseline": None if baseline is None else rec(baseline),
        "pareto": [rec(r) for r in pareto],
        "current_table": _table(current_table),
        "proposed_table": _table(proposed),
        "note": note,
    }


def format_proposal(proposal: dict[str, Any]) -> str:
    """A short human-readable summary with a paste-ready table."""
    chosen = proposal["chosen"]
    lines = [
        proposal["status"],
        f"{proposal['table']}: gains {tuple(chosen['gains'])} for targets in "
        f"[{proposal['segment'][0]:g}, {proposal['segment'][1]:g}) K",
        f"evidence: trial {chosen['trial_id']} (run {chosen['run_uid']}), "
        f"status {chosen['status']}",
    ]
    keys = proposal["objectives"] or list(chosen["summary"])
    base = proposal["baseline"]
    for key in keys:
        new = chosen["summary"].get(key)
        old = base["summary"].get(key) if base else None
        lines.append(
            f"  {key:>24}: {_fmt(new)}" + (f"  (baseline {_fmt(old)})" if base else "")
        )
    if proposal["targets_not_covered"]:
        lines.append(f"targets not covered: {proposal['targets_not_covered']}")
    thr = tuple(proposal["proposed_table"]["thresholds"])
    pids = tuple(tuple(p) for p in proposal["proposed_table"]["pids"])
    lines.append(f"{proposal['table']}=(\n    {thr!r},\n    {pids!r},\n)")
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def write_proposal(proposal: dict[str, Any], path: str | Path) -> Path:
    """Write the proposal as JSON (and refuse to overwrite an existing file)."""
    path = Path(path)
    with path.open("x") as f:
        json.dump(proposal, f, indent=2)
        f.write("\n")
    return path
