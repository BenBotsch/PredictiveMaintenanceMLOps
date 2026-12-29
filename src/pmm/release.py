"""The published model: the bundle attached to a GitHub release, pinned by SHA-256.

Models are trained and released by hand. CI and anyone without a trained model fetch exactly this
bundle, so publishing another model means changing the constants below in a reviewed commit.
"""

import hashlib
from operator import methodcaller
from pathlib import Path

import httpx

from pmm.bundle import METADATA_FILE, MODEL_FILE, BundleError, write_atomic

VERSION = "2"
URL = f"https://github.com/BenBotsch/PredictiveMaintenanceMLOps/releases/download/model-v{VERSION}"
# The metadata comes last, as in `bundle.save`: it names the model file it belongs to.
SHA256 = {
    MODEL_FILE: "b88262cf95189148060ba88b99872392528ef207f68c917f4197c5e87d843831",
    METADATA_FILE: "0ccea49e5d6d74dfbe49bd45ce1be75b94c1923eb8e9a67554a1e6e74c0c8f2e",
}


def _matches(content: bytes, name: str) -> bool:
    return hashlib.sha256(content).hexdigest() == SHA256[name]


def fetch(directory: Path, client: httpx.Client | None = None) -> Path:
    """Download the published bundle into ``directory`` and check every file.

    Files that already match are kept; others are replaced, but only after all downloads passed.

    Raises:
        BundleError: If a download does not match its pinned SHA-256.
        httpx.HTTPError: If a file cannot be downloaded.
    """
    outdated = [
        name
        for name in SHA256
        if not (directory / name).is_file() or not _matches((directory / name).read_bytes(), name)
    ]
    if not outdated:
        return directory
    own = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    contents = {}
    try:
        for name in outdated:
            response = client.get(f"{URL}/{name}")
            response.raise_for_status()
            if not _matches(response.content, name):
                raise BundleError(f"{URL}/{name} does not match its pinned SHA-256")
            contents[name] = response.content
    finally:
        if own:
            client.close()
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in contents.items():
        write_atomic(directory / name, methodcaller("write_bytes", content))
    return directory
