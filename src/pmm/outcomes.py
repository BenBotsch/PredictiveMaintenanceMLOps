"""Model quality on labelled readings: what happened, compared with the test split.

``pmm drift`` sees only the inputs. Whether the model still predicts well needs labels, the
failures that actually happened. This module scores labelled readings at the served threshold and
compares precision and recall with the test metrics stored in the bundle.

A metric counts as below only if even the upper end of its 95 % Wilson interval is under the test
value, so a few unlucky cases do not raise an alarm. The test value itself is taken as exact,
because the bundle does not store the counts behind it.

The CSV checks are here for both commands: ``pmm drift`` reads the same readings without labels.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from pmm.api import Reading
from pmm.bundle import Bundle
from pmm.data import TARGET, DatasetError
from pmm.model import score

# Precision and recall are shares of counted cases, so they get an interval and a verdict.
COMPARED = ("precision", "recall")
# These need both outcomes and are only shown next to the test value.
OVERALL = ("f1", "pr_auc", "roc_auc")


@dataclass(frozen=True, slots=True)
class Metric:
    """One metric on the labelled readings next to its test value.

    ``value`` is None where the readings cannot define it; ``interval`` exists for shares only.
    """

    name: str
    value: float | None
    test: float
    interval: tuple[float, float] | None = None

    @property
    def below(self) -> bool:
        """Whether the whole interval lies under the test value."""
        return self.interval is not None and self.interval[1] < self.test


@dataclass(frozen=True, slots=True)
class Comparison:
    """Counts at the served threshold and the metrics that follow from them."""

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    metrics: list[Metric]


def wilson(detected: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a share; it stays inside 0..1 and holds up for few cases.

    Raises:
        ValueError: If there is no case to take a share of.
    """
    if total <= 0:
        msg = "a share needs at least one case"
        raise ValueError(msg)
    share = detected / total
    scale = 1 + z**2 / total
    centre = (share + z**2 / (2 * total)) / scale
    half = z * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2)) / scale
    # At 0 % and 100 % rounding can put a limit just past the share, which is always inside.
    return max(0.0, min(share, centre - half)), min(1.0, max(share, centre + half))


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a CSV that has at least these columns and one row."""
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError) as error:
        msg = f"cannot read {path}: {error}"
        raise DatasetError(msg) from error
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        msg = f"{path} lacks the columns {', '.join(missing)}"
        raise DatasetError(msg)
    if frame.empty:
        msg = f"{path} has no readings"
        raise DatasetError(msg)
    return frame


def _validate(path: Path, frame: pd.DataFrame) -> pd.DataFrame:
    """The readings of a frame, each checked like the API checks its input."""
    readings = []
    records = frame[list(Reading.model_fields)].to_dict("records")
    for row, record in enumerate(records, start=1):
        try:
            readings.append(Reading.model_validate(record).model_dump())
        except ValidationError as error:
            first = error.errors()[0]
            msg = f"{path}, data row {row}: {first['loc'][0]}: {first['msg']}"
            raise DatasetError(msg) from error
    return pd.DataFrame(readings)


def load_readings(path: Path) -> pd.DataFrame:
    """Read readings from a CSV; other columns are ignored.

    Raises:
        DatasetError: If the file cannot be read, is empty, lacks a column or has a reading that
            the API would reject.
    """
    return _validate(path, _read(path, list(Reading.model_fields)))


def load(path: Path) -> pd.DataFrame:
    """Read labelled readings: like ``load_readings``, plus the ``failure`` column.

    Raises:
        DatasetError: As ``load_readings``, and for a label other than 0 or 1.
    """
    frame = _read(path, [*Reading.model_fields, TARGET])
    wrong = ~frame[TARGET].isin([0, 1]).to_numpy()
    if wrong.any():
        msg = f"{path}, data row {int(wrong.argmax()) + 1}: {TARGET} must be 0 or 1"
        raise DatasetError(msg)
    return _validate(path, frame).assign(**{TARGET: frame[TARGET].to_numpy().astype(int)})


def compare(served: Bundle, frame: pd.DataFrame) -> Comparison:
    """Score labelled readings at the served threshold and compare them with the test metrics."""
    threshold = served.metadata.threshold
    inputs = frame[list(Reading.model_fields)]
    probability = np.asarray(served.model.predict_proba(inputs))[:, 1]
    flagged = probability >= threshold
    actual = frame[TARGET].to_numpy() == 1
    hits = int((flagged & actual).sum())
    test = served.metadata.test_metrics

    # Precision is a share of the flagged readings, recall a share of the failures.
    totals = {"precision": int(flagged.sum()), "recall": int(actual.sum())}
    metrics = [
        Metric(name, hits / total, test[name], wilson(hits, total))
        if (total := totals[name])
        else Metric(name, None, test[name])
        for name in COMPARED
    ]
    both = actual.any() and not actual.all()
    overall = score(actual, probability, threshold).to_dict() if both else {}
    metrics += [Metric(name, overall.get(name), test[name]) for name in OVERALL]

    return Comparison(
        true_positive=hits,
        false_positive=int((flagged & ~actual).sum()),
        false_negative=int((~flagged & actual).sum()),
        true_negative=int((~flagged & ~actual).sum()),
        metrics=metrics,
    )


def table(comparison: Comparison) -> str:
    """The comparison as plain text for the command line."""
    c = comparison
    lines = [
        f"failures found {c.true_positive}, missed {c.false_negative}, "
        f"false alarms {c.false_positive}, correctly passed {c.true_negative}",
        "",
        f"{'metric':<10} {'here':>6}  {'95 % interval':<13}  {'test':>6}",
    ]
    for m in c.metrics:
        # Four digits as in the bundle; fewer would round its value and ours differently.
        value = "n/a" if m.value is None else f"{m.value:.4f}"
        interval = "" if m.interval is None else f"{m.interval[0]:.3f}-{m.interval[1]:.3f}"
        verdict = "  below" if m.below else ""
        lines.append(f"{m.name:<10} {value:>6}  {interval:<13}  {m.test:>6.4f}{verdict}")
    return "\n".join(lines)
