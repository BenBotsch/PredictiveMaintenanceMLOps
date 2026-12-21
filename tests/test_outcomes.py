from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from pmm import outcomes
from pmm.bundle import Bundle
from pmm.cli import EXIT_FINDING, main
from pmm.data import TARGET, DatasetError, split
from tests.conftest import readings


def scored_split() -> pd.DataFrame:
    """The test split the shared bundle was scored on."""
    return split(readings(1500)).test


def calm(rows: int) -> pd.DataFrame:
    """Readings far from any failure rule, none of which failed."""
    return readings(rows).assign(
        torque_nm=30.0, rotational_speed_rpm=1500.0, tool_wear_min=20.0, failure=0
    )


def missed_failures() -> pd.DataFrame:
    """The test split plus failures on readings that look harmless."""
    return pd.concat([scored_split(), calm(100).assign(failure=1)], ignore_index=True)


def by_name(comparison: outcomes.Comparison) -> dict[str, outcomes.Metric]:
    return {m.name: m for m in comparison.metrics}


def test_the_test_split_reproduces_the_test_metrics(served: Bundle) -> None:
    frame = scored_split()

    comparison = outcomes.compare(served, frame)

    for metric in comparison.metrics:
        assert metric.value == pytest.approx(served.metadata.test_metrics[metric.name], abs=1e-4)
    assert not any(m.below for m in comparison.metrics)
    assert comparison.true_positive + comparison.false_negative == frame[TARGET].sum()
    assert len(frame) == (
        comparison.true_positive
        + comparison.false_positive
        + comparison.false_negative
        + comparison.true_negative
    )


def test_missed_failures_put_recall_below_the_test_value(served: Bundle) -> None:
    metrics = by_name(outcomes.compare(served, missed_failures()))

    assert metrics["recall"].below
    assert metrics["recall"].interval is not None
    assert metrics["recall"].interval[1] < metrics["recall"].test
    assert not metrics["precision"].below


def test_metrics_without_a_case_to_count_are_undefined(served: Bundle) -> None:
    comparison = outcomes.compare(served, calm(50))

    assert comparison.true_negative == 50
    assert all(m.value is None and not m.below for m in comparison.metrics)
    assert "n/a" in outcomes.table(comparison)


def share(here: tuple[int, int], tested: tuple[int, int]) -> outcomes.Metric:
    """Recall of ``here`` (hits, cases) next to the recall of a test split."""
    return outcomes.Metric(
        "recall",
        here[0] / here[1],
        tested[0] / tested[1],
        outcomes.wilson(*here),
        outcomes.wilson(*tested),
    )


@pytest.mark.parametrize(
    ("here", "tested", "below"),
    [
        # Newcombe (1998): the difference of 48/80 and 56/70 lies between -0.33 and -0.05.
        ((48, 80), (56, 70), True),
        ((1, 2), (3, 4), False),
        # The same drop from 0.75 to 0.65 counts only if the test value rests on enough cases.
        ((650, 1000), (30, 40), False),
        ((650, 1000), (750, 1000), True),
        ((750, 1000), (30, 40), False),
    ],
)
def test_below_needs_more_than_the_uncertainty_of_both_sides(
    here: tuple[int, int], tested: tuple[int, int], below: bool
) -> None:
    assert share(here, tested).below is below


def test_a_test_split_without_cases_gives_no_verdict() -> None:
    metric = outcomes.Metric("precision", 0.0, 0.0, outcomes.wilson(0, 10))

    assert not metric.below


def test_wilson_interval_stays_inside_zero_and_one_for_few_cases() -> None:
    assert outcomes.wilson(1, 4) == pytest.approx((0.0456, 0.6994), abs=1e-4)
    low, high = outcomes.wilson(0, 2)
    assert low == 0
    assert 0 < high < 1
    assert outcomes.wilson(13, 13)[1] == 1
    for total in range(1, 60):
        for detected in (0, total):
            low, high = outcomes.wilson(detected, total)
            assert low <= detected / total <= high
    with pytest.raises(ValueError, match="at least one case"):
        outcomes.wilson(0, 0)


def test_load_ignores_extra_columns(tmp_path: Path) -> None:
    csv = tmp_path / "labelled.csv"
    readings(20).assign(machine="press-1").to_csv(csv, index=False)

    frame = outcomes.load(csv)

    assert "machine" not in frame.columns
    assert len(frame) == 20


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop(columns=["failure", "torque_nm"]), "columns torque_nm, failure"),
        (lambda f: f.head(0), "no readings"),
        (lambda f: f.assign(failure=[0, 2, 0]), "data row 2: failure must be 0 or 1"),
        (lambda f: f.assign(failure=[0, 0, None]), "data row 3: failure must be 0 or 1"),
        (lambda f: f.assign(torque_nm=[40, -1, 40]), "data row 2: torque_nm"),
        (lambda f: f.assign(air_temp_k=[300, 300, None]), "data row 3: air_temp_k"),
        (lambda f: f.assign(type=["L", "X", "M"]), "data row 2: type"),
    ],
)
def test_load_rejects_unusable_files(
    tmp_path: Path, change: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    csv = tmp_path / "labelled.csv"
    change(readings(3)).to_csv(csv, index=False)

    with pytest.raises(DatasetError, match=message):
        outcomes.load(csv)


@pytest.mark.parametrize("content", [None, ""])
def test_load_rejects_a_missing_or_blank_file(tmp_path: Path, content: str | None) -> None:
    csv = tmp_path / "labelled.csv"
    if content is not None:
        csv.write_text(content, encoding="utf-8")

    with pytest.raises(DatasetError, match="cannot read"):
        outcomes.load(csv)


def test_cli_prints_the_comparison(
    tmp_path: Path, bundle_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "labelled.csv"
    scored_split().to_csv(csv, index=False)

    main(["evaluate", str(csv), "--bundle", str(bundle_dir)])

    out = capsys.readouterr().out
    assert "225 readings, model version 1" in out
    assert "recall" in out and "below" not in out


def test_cli_exits_with_its_own_status_when_a_metric_is_below(
    tmp_path: Path, bundle_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = tmp_path / "labelled.csv"
    missed_failures().to_csv(csv, index=False)

    with pytest.raises(SystemExit) as stopped:
        main(["evaluate", str(csv), "--bundle", str(bundle_dir)])

    assert stopped.value.code == EXIT_FINDING
    assert "below" in capsys.readouterr().out


def test_cli_reports_an_unusable_file(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="cannot read"):
        main(["evaluate", str(tmp_path / "none.csv")])
