"""The serving bundle: the model, its threshold and the reference for drift checks.

The API and the container read only this directory, so serving needs neither MLflow nor the
training data.
"""

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace
from importlib.metadata import version as installed_version
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io
from sklearn.pipeline import Pipeline

from pmm.data import NUMERIC
from pmm.model import TRUSTED_TYPES

# skops instead of pickle: loading runs no code beyond the trusted types.
MODEL_FILE = "model.skops"
METADATA_FILE = "metadata.json"
BINS = 10
SCHEMA_VERSION = 1
# A model is only valid for the library versions that wrote it.
RUNTIME_PACKAGES = ("scikit-learn", "numpy")


class BundleError(Exception):
    """The bundle is incomplete, altered, of another schema or built for other libraries."""


@dataclass(frozen=True, slots=True)
class Metadata:
    """What the API reports about the model it serves."""

    name: str
    version: str
    run_id: str
    threshold: float
    test_metrics: dict[str, float]
    # Per numeric feature: inner decile edges and the share of training rows in each bin.
    reference: dict[str, dict[str, list[float]]]
    # Set by :func:`save`: the bundle's schema, the model file's SHA-256 and the library versions.
    schema_version: int = SCHEMA_VERSION
    model_sha256: str = ""
    runtime: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Bundle:
    """A loaded model with its metadata."""

    model: Pipeline
    metadata: Metadata


def reference_of(train: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    """Decile edges and bin shares of each numeric feature in the training data."""
    reference = {}
    for column in NUMERIC:
        values = train[column].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, BINS + 1)[1:-1]))
        counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
        reference[column] = {
            "edges": [float(e) for e in edges],
            "shares": [float(c) / len(values) for c in counts],
        }
    return reference


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """Write to a temporary file next to ``path`` and rename it, so no reader sees half a file."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save(directory: Path, model: Pipeline, metadata: Metadata) -> Path:
    """Write the model and its metadata to ``directory``.

    The metadata is written last and records the model's SHA-256, so a write that stops half way
    is detected by :func:`load` instead of serving a model with the wrong metadata.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _write_atomic(directory / MODEL_FILE, lambda path: skops.io.dump(model, path))
    metadata = replace(
        metadata,
        schema_version=SCHEMA_VERSION,
        model_sha256=_sha256(directory / MODEL_FILE),
        runtime={name: installed_version(name) for name in RUNTIME_PACKAGES},
    )
    text = json.dumps(asdict(metadata), indent=2) + "\n"
    _write_atomic(directory / METADATA_FILE, lambda path: path.write_text(text, encoding="utf-8"))
    return directory


def load(directory: Path) -> Bundle:
    """Read a bundle written by :func:`save`.

    Raises:
        FileNotFoundError: If the model or its metadata is missing.
        BundleError: If the metadata does not fit this code, the model file does not match its
            SHA-256 or the libraries differ from those that trained the model.
    """
    raw = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
    known = {f.name for f in fields(Metadata)}
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise BundleError(f"{directory} is not a bundle of schema {SCHEMA_VERSION}")
    if set(raw) != known:
        raise BundleError(f"{directory} metadata fields differ: {sorted(set(raw) ^ known)}")
    metadata = Metadata(**raw)
    if _sha256(directory / MODEL_FILE) != metadata.model_sha256:
        raise BundleError(f"{directory / MODEL_FILE} does not match its recorded SHA-256")
    now = {name: installed_version(name) for name in RUNTIME_PACKAGES}
    if now != metadata.runtime:
        raise BundleError(f"bundle was built with {metadata.runtime}, this is {now}")
    # Only after the checks: skops runs its own type audit on the verified file.
    model = skops.io.load(directory / MODEL_FILE, trusted=TRUSTED_TYPES)
    return Bundle(model, metadata)
