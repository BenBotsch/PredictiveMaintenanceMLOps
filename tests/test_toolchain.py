import re
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_ci_and_the_image_pin_the_same_uv_version() -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    ci = re.findall(r'^\s*UV_VERSION: "(\d+\.\d+\.\d+)"$', workflow, re.MULTILINE)
    image = re.findall(
        r"^FROM ghcr\.io/astral-sh/uv:(\d+\.\d+\.\d+) AS uv$", dockerfile, re.MULTILINE
    )

    assert len(ci) == 1
    assert image == ci
    # Every setup step has to use it; without a version it installs the latest one.
    assert workflow.count("astral-sh/setup-uv@") == workflow.count("version: ${{ env.UV_VERSION }}")
