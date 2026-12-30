import json
import math

import numpy as np
import pytest

from pdftools.lakeshore import lookup_pids
from pdftools.pid_tuning.adapter import TrialRecord
from pdftools.pid_tuning.config import BandSpec, Gains, TrialConfig, TrialTiming
from pdftools.pid_tuning.export import (
    band_segment,
    build_proposal,
    format_proposal,
    replace_segment,
    write_proposal,
)
from pdftools.pid_tuning.history import (
    CHANNEL_COLUMNS,
    comparability_problems,
    control_channel,
    describe_log,
    historical_trial,
    load_pvlog_csv,
    plot_log,
    score_log_steps,
    seed_points,
    segment_steps,
    validate_log,
)
from pdftools.pid_tuning.scoring import DEFAULT_OBJECTIVES, ScoreSpec, score_trial

HEADER = (
    "epoch,time-since,Sample Holder Cernox (K),Cold Finger (K),Sample Holder Si (K),"
    "Cryostat Stinger-412 (K),Setpoint RBV (K),Output (%),P RBV,I RBV,D RBV,"
    "Ramp Rate (degC/min),Range RBV,Input Channel for test"
)
T0 = 1_779_584_935.0
TIMING = TrialTiming(
    tolerance=0.5,
    dwell=60,
    settle_window=600,
    steady_window=120,
    pre_roll=120,
    reset_timeout=1800,
)


def synthetic_log(
    targets=(100.0, 110.0, 120.0),
    hold=900,
    ramp=5.0,
    tau=30.0,
    gains=(50.0, 10.0, 1.0),
    ramped_readback=False,
) -> bytes:
    """A pvlog file: first-order response on input C following ramped steps."""
    rows = []
    t = 0.0
    temp = targets[0]
    sp_rb = targets[0]
    for k, target in enumerate(targets):
        prev = targets[k - 1] if k else target
        for n in range(hold):
            ref = prev + math.copysign(
                min(n * ramp / 60, abs(target - prev)), target - prev
            )
            temp += (ref - temp) * (1 - math.exp(-1 / tau))
            sp_rb = ref if ramped_readback else target
            rows.append(
                f"{T0 + t:.4f},{t:.2f},{temp + 0.3:.4f},{temp - 20:.4f},{temp:.4f},"
                f"6.7,{sp_rb:.4f},40.0,{gains[0]},{gains[1]},{gains[2]},{ramp},3,3"
            )
            t += 1.0
    return ("\n".join([HEADER, *rows]) + "\n").encode()


def test_load_handles_comments_nul_repeated_header_and_blanks():
    lines = synthetic_log().decode().splitlines()
    lines[5] = lines[5].replace(",40.0,", ",,")  # disconnected PV
    lines.insert(10, HEADER)  # old logger re-wrote its header
    lines.insert(11, "1,2,3")  # truncated row
    raw = ("# cooldown test\n# pvlog: started 2026\n" + "\n".join(lines)).encode()
    raw = raw[:300] + b"\x00\x00" + raw[300:]
    log = load_pvlog_csv(raw)
    assert log.notes == ["cooldown test", "pvlog: started 2026"]
    assert len(log.t) == 2700
    assert math.isnan(log.columns["Output (%)"][4])
    joined = " ".join(log.load_warnings)
    assert "NUL" in joined and "repeated header" in joined and "wrong number" in joined


def test_load_rejects_unknown_format():
    with pytest.raises(ValueError, match="epoch,time-since"):
        load_pvlog_csv(b"time,value\n1,2\n")


def test_validate_flags_time_and_range_problems(tmp_path):
    log = load_pvlog_csv(synthetic_log())
    assert validate_log(log) == []
    t = log.columns["epoch"]
    t[100] = t[99] - 5  # clock goes backwards
    t[200:] += 600  # ten-minute gap
    log.columns["Sample Holder Si (K)"][50] = -3.0
    log.columns["P RBV"][60] = 5000
    issues = " | ".join(validate_log(log))
    assert "backwards" in issues and "gap" in issues
    assert "Sample Holder Si" in issues and "P RBV" in issues
    path = tmp_path / "log.csv"
    path.write_bytes(synthetic_log())
    summary = describe_log(load_pvlog_csv(path))
    assert summary["rows"] == 2700 and summary["median_interval_s"] == 1.0
    assert summary["start_utc"].startswith("2026-05-24")


def test_control_channel_from_out_sel_code():
    log = load_pvlog_csv(synthetic_log())
    assert control_channel(log) == "C"
    assert control_channel(log, "A") == "A"
    del log.columns["Input Channel for test"]
    with pytest.raises(ValueError, match="pass channel"):
        control_channel(log)


@pytest.mark.parametrize("ramped", [False, True])
def test_segment_steps_jumping_or_ramping_readback(ramped):
    log = load_pvlog_csv(synthetic_log(ramped_readback=ramped))
    steps = segment_steps(log)
    assert [(s.window.previous_target, s.window.target) for s in steps] == [
        (100, 110),
        (110, 120),
    ]
    assert all(s.ramped_readback == ramped for s in steps)
    assert all(s.gains == Gains(50, 10, 1) for s in steps)
    assert steps[0].window.ramp_rate == 5.0 and steps[0].channel == "C"
    metrics = score_log_steps(log, steps, ScoreSpec.from_timing(TIMING))
    assert metrics.n_invalid == 0
    assert all(m.overshoot == 0 for m in metrics.steps)


def test_historical_run_scored_like_a_trial_and_used_as_seed():
    log = load_pvlog_csv(synthetic_log())
    steps = segment_steps(log)
    config = TrialConfig(BandSpec(100, 120, 10, 5), TIMING)
    assert comparability_problems(steps, config, channel="C", heater_range=3) == []
    metrics = historical_trial(log, steps, config)
    assert metrics.status == "ok"
    points, rejected = seed_points(
        [(log, steps)], config, DEFAULT_OBJECTIVES, channel="C", heater_range=3
    )
    assert rejected == []
    assert points[0]["P"] == 50 and set(DEFAULT_OBJECTIVES) <= set(points[0])

    # Same data against a different plan is rejected with reasons.
    other = TrialConfig(BandSpec(100, 120, 10, 2), TIMING)
    problems = comparability_problems(steps, other, channel="A", heater_range=2)
    text = " ".join(problems)
    assert "ramp" in text and "input C" in text and "heater range" in text
    _, rejected = seed_points(
        [(log, steps)], other, DEFAULT_OBJECTIVES, channel="C", heater_range=3
    )
    assert len(rejected) == 1


def test_changing_gains_are_not_comparable():
    raw = synthetic_log().decode().replace(",50.0,10.0,1.0,", ",60.0,10.0,1.0,", 1200)
    steps = segment_steps(load_pvlog_csv(raw.encode()))
    config = TrialConfig(BandSpec(100, 120, 10, 5), TIMING)
    assert any(
        "gains" in p
        for p in comparability_problems(steps, config, channel="C", heater_range=3)
    )


def test_plot_log(tmp_path):
    log = load_pvlog_csv(synthetic_log())
    path = tmp_path / "log.png"
    fig = plot_log(log, segment_steps(log), tolerance=0.5, path=path)
    assert path.stat().st_size > 10_000
    assert len(fig.axes) == 3
    import matplotlib.pyplot as plt

    plt.close(fig)


TABLE = ((140, 270, 300), ((50, 10, 1), (25, 6, 3), (26, 5, 3), (26, 5, 3)))


def test_replace_segment_only_changes_band():
    new = replace_segment(TABLE, 150, 250.001, Gains(30, 7, 2))
    assert new[0] == (140, 150, 250.001, 270)
    for target in (5, 139.9, 140, 149.9, 251, 269, 270, 299, 300, 500):
        assert lookup_pids(new, target) == lookup_pids(TABLE, target), target
    for target in (150, 200, 250):
        assert lookup_pids(new, target) == (30, 7, 2)
    # Equal neighbours merge: the last two original entries were identical.
    assert len(new[1]) == len(new[0]) + 1
    with pytest.raises(ValueError):
        replace_segment(TABLE, 200, 100, Gains(1, 1, 1))


def _record(gains, status_ok=True, uid="run1"):
    t = np.arange(0, 700.0)
    y = np.full_like(t, 110.0 if status_ok else 105.0)
    from pdftools.pid_tuning.scoring import StepWindow

    metrics = score_trial(
        t, y, [StepWindow(0, 100, 110, 0, 699, 5)], ScoreSpec.from_timing(TIMING)
    )
    return TrialRecord("t", uid, 0, gains, metrics, metrics.summary())


def test_proposal_is_a_reviewable_file(tmp_path):
    band = BandSpec(150, 250, 20, 5)
    assert band_segment(band) == (170, 250.001)
    proposal = build_proposal(
        band,
        _record(Gains(30, 7, 2), uid="chosen"),
        TABLE,
        baseline=_record(None, False, uid="base"),
        objectives=DEFAULT_OBJECTIVES,
    )
    assert proposal["status"].startswith("PROPOSAL - not installed")
    assert proposal["table"] == "heating_pids"
    assert proposal["chosen"]["run_uid"] == "chosen"
    assert proposal["targets_not_covered"] == []
    text = format_proposal(proposal)
    assert "heating_pids=(" in text and "(baseline" in text
    path = write_proposal(proposal, tmp_path / "proposal.json")
    assert json.loads(path.read_text())["proposed_table"]["thresholds"][1] == 170
    with pytest.raises(FileExistsError):
        write_proposal(proposal, path)
    with pytest.raises(ValueError, match="invalid"):
        bad = _record(Gains(1, 1, 1))
        bad.metrics = type(bad.metrics)(steps=bad.metrics.steps, problems=("x",))
        build_proposal(band, bad, TABLE)


def test_channel_columns_match_logger_config():
    assert CHANNEL_COLUMNS["C"] == "Sample Holder Si (K)"
