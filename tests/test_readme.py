import json
from pathlib import Path

import pytest
from figkit.cli import main

ROOT = Path(__file__).parents[1]


def test_readme_shows_every_figure_with_the_texts_of_the_manifest(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(ROOT)
    readme = Path("README.md").read_text(encoding="utf-8")
    page = Path("docs/figures/page")
    manifest = json.loads((page / "figures.json").read_text(encoding="utf-8"))

    for figure in manifest["figures"]:
        assert main(["embed", str(page), figure["name"], "--language", "en", "--caption"]) == 0
        assert capsys.readouterr().out in readme, figure["name"]
