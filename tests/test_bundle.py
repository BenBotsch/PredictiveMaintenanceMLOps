import json
from pathlib import Path

import pytest

from pmm import bundle


def _copy(served: bundle.Bundle, tmp_path: Path) -> Path:
    bundle.save(tmp_path, served.model, served.metadata)
    return tmp_path


def test_save_records_hash_schema_and_runtime(served: bundle.Bundle, tmp_path: Path) -> None:
    directory = _copy(served, tmp_path)
    loaded = bundle.load(directory)
    assert loaded.metadata.schema_version == bundle.SCHEMA_VERSION
    assert len(loaded.metadata.model_sha256) == 64
    assert set(loaded.metadata.runtime) == set(bundle.RUNTIME_PACKAGES)
    assert not list(directory.glob("*.tmp"))


def test_load_rejects_a_changed_model_file(served: bundle.Bundle, tmp_path: Path) -> None:
    directory = _copy(served, tmp_path)
    with (directory / bundle.MODEL_FILE).open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(bundle.BundleError, match="SHA-256"):
        bundle.load(directory)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"schema_version": 0}, "schema"),
        ({"extra": 1}, "fields differ"),
        ({"runtime": {"scikit-learn": "0.0", "numpy": "0.0"}}, "built with"),
    ],
)
def test_load_rejects_foreign_metadata(
    served: bundle.Bundle, tmp_path: Path, change: dict[str, object], message: str
) -> None:
    directory = _copy(served, tmp_path)
    path = directory / bundle.METADATA_FILE
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}), encoding="utf-8")
    with pytest.raises(bundle.BundleError, match=message):
        bundle.load(directory)
