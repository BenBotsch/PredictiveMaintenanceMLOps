from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pmm.bundle import reference_of
from pmm.cli import EXIT_FINDING, main
from pmm.data import NUMERIC
from pmm.drift import ALERT, MIN_BATCH, WARN, psi, report
from tests.conftest import readings


def test_same_distribution_is_stable_and_a_shift_alerts() -> None:
    reference = reference_of(readings(5000, seed=0))
    current = readings(2000, seed=1)
    current["torque_nm"] += 15

    by_feature = {d.feature: d for d in report(reference, current)}

    assert by_feature["torque_nm"].level == "alert"
    assert by_feature["torque_nm"].psi > ALERT
    assert all(d.psi < WARN for name, d in by_feature.items() if name != "torque_nm")
    assert report(reference, current)[0].feature == "torque_nm"


def test_values_outside_every_bin_stay_finite() -> None:
    reference = {"edges": [1.0, 2.0], "shares": [0.0, 0.5, 0.5]}

    value = psi(reference, np.array([5.0, 6.0]))

    assert np.isfinite(value) and value > ALERT


def test_the_smallest_batch_without_drift_does_not_warn() -> None:
    # As many reference rows as the training split of AI4I. At 100 readings most batches would warn.
    reference = reference_of(readings(7000, seed=0))

    worst = [report(reference, readings(MIN_BATCH, seed=seed))[0].psi for seed in range(1, 51)]

    assert max(worst) < WARN


def test_cli_rejects_a_batch_below_the_minimum(tmp_path: Path) -> None:
    csv = tmp_path / "readings.csv"
    readings(MIN_BATCH - 1).to_csv(csv, index=False)

    with pytest.raises(SystemExit, match=f"at least {MIN_BATCH} readings"):
        main(["drift", str(csv)])


def test_cli_reports_the_psi_of_every_numeric_input(
    tmp_path: Path, bundle_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "readings.csv"
    readings(MIN_BATCH).assign(machine="press-1").to_csv(csv, index=False)

    main(["drift", str(csv), "--bundle", str(bundle_dir)])

    lines = capsys.readouterr().out.splitlines()
    assert sorted(line.split()[0] for line in lines) == sorted(NUMERIC)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop(columns="torque_nm"), "lacks the columns torque_nm"),
        (lambda f: f.assign(torque_nm=-1.0), "data row 1: torque_nm"),
    ],
)
def test_cli_rejects_readings_the_api_would_reject(
    tmp_path: Path, change: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    csv = tmp_path / "readings.csv"
    change(readings(MIN_BATCH)).to_csv(csv, index=False)

    with pytest.raises(SystemExit, match=message):
        main(["drift", str(csv)])


@pytest.mark.parametrize(("offset", "level"), [(4, "warn"), (15, "alert")])
def test_cli_exits_with_its_own_status_on_an_alert_only(
    tmp_path: Path,
    bundle_dir: Path,
    capsys: pytest.CaptureFixture[str],
    offset: float,
    level: str,
) -> None:
    csv = tmp_path / "readings.csv"
    frame = readings(MIN_BATCH)
    frame.assign(torque_nm=frame["torque_nm"] + offset).to_csv(csv, index=False)

    try:
        main(["drift", str(csv), "--bundle", str(bundle_dir)])
        status: str | int | None = 0
    except SystemExit as stopped:
        status = stopped.code

    torque = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("torque_nm"))
    assert torque.endswith(level)
    assert status == (EXIT_FINDING if level == "alert" else 0)
