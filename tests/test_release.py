import hashlib
import json
from pathlib import Path

import httpx
import pytest

from pmm import release
from pmm.bundle import METADATA_FILE, MODEL_FILE, BundleError
from pmm.cli import main
from pmm.data import CSV_NAME
from pmm.release import fetch

FILES = {MODEL_FILE: b"model", METADATA_FILE: b"metadata"}


@pytest.fixture(autouse=True)
def pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in FILES.items()}
    monkeypatch.setattr(release, "SHA256", hashes)


def hub(files: dict[str, bytes], requested: list[str] | None = None) -> httpx.Client:
    """A release with ``files``; the names of the requested files are added to ``requested``."""

    def answer(request: httpx.Request) -> httpx.Response:
        url, _, name = str(request.url).rpartition("/")
        assert url == release.URL
        if requested is not None:
            requested.append(name)
        return httpx.Response(200, content=files[name]) if name in files else httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(answer))


def written(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def test_fetch_writes_the_published_files(tmp_path: Path) -> None:
    directory = fetch(tmp_path / "bundle", hub(FILES))

    assert written(directory) == FILES


def test_fetch_replaces_only_files_that_differ(tmp_path: Path) -> None:
    (tmp_path / MODEL_FILE).write_bytes(FILES[MODEL_FILE])
    (tmp_path / METADATA_FILE).write_bytes(b"another export")
    requested: list[str] = []

    fetch(tmp_path, hub(FILES, requested))
    fetch(tmp_path, hub(FILES, requested))

    assert requested == [METADATA_FILE]
    assert written(tmp_path) == FILES


def test_a_changed_download_leaves_the_bundle_untouched(tmp_path: Path) -> None:
    (tmp_path / MODEL_FILE).write_bytes(b"old model")
    changed = {**FILES, METADATA_FILE: b"changed"}

    with pytest.raises(BundleError, match=r"metadata\.json does not match its pinned SHA-256"):
        fetch(tmp_path, hub(changed))

    assert written(tmp_path) == {MODEL_FILE: b"old model"}


def test_a_missing_release_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        fetch(tmp_path / "bundle", hub({}))

    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize("error", [BundleError("wrong checksum"), httpx.ConnectError("no network")])
def test_a_failed_fetch_ends_the_command_with_its_reason(
    error: Exception, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(directory: Path) -> Path:
        raise error

    monkeypatch.setattr(release, "fetch", fail)

    with pytest.raises(SystemExit, match=f"fetch failed: {error}"):
        main(["fetch", "--out", str(tmp_path)])


def test_a_changed_dataset_ends_the_download_with_its_reason(tmp_path: Path) -> None:
    (tmp_path / CSV_NAME).write_text("changed", encoding="utf-8")

    with pytest.raises(SystemExit, match=r"download failed: .*SHA-256"):
        main(["--data", str(tmp_path), "download"])


def test_the_published_report_describes_the_published_model() -> None:
    path = Path(__file__).parents[1] / "results/report.json"
    report = json.loads(path.read_text(encoding="utf-8"))

    assert report["model_version"] == release.VERSION
