"""Keeps the deployment files in step with the code they describe."""

import re
import tomllib
from pathlib import Path

from pmm.drift import ALERT

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "deploy" / "helm" / "pmm"


def test_chart_app_version_is_the_package_version() -> None:
    """The chart deploys the image that the package version names."""
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    chart = (CHART / "Chart.yaml").read_text()

    assert re.search(rf'^appVersion: "{re.escape(version)}"$', chart, re.MULTILINE)


def test_drift_alert_level_is_the_one_of_the_drift_check() -> None:
    """Prometheus alerts at the PSI where `pmm drift` reports an alert."""
    values = (CHART / "values.yaml").read_text()

    match = re.search(r"^  driftPsi: ([0-9.]+)$", values, re.MULTILINE)

    assert match is not None
    assert float(match.group(1)) == ALERT


def test_prometheus_image_is_pinned_to_a_version() -> None:
    """A floating tag would change the monitoring between two installs."""
    values = (CHART / "values.yaml").read_text()

    assert re.search(r"^  image: prom/prometheus:v\d+\.\d+\.\d+$", values, re.MULTILINE)


def test_chart_runs_as_the_user_of_the_image() -> None:
    """Kubernetes cannot verify the named user of the image, so the chart sets the uid."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    uid = re.search(r"--uid (\d+)", dockerfile)
    api = (CHART / "templates" / "api.yaml").read_text()

    assert uid is not None
    assert f"runAsUser: {uid.group(1)}" in api


MONITORING = ROOT / "deploy" / "monitoring"


def test_local_alerts_match_the_chart() -> None:
    """The compose stack shows the same alerts with the same limits as the cluster."""
    values = (CHART / "values.yaml").read_text()
    chart = (CHART / "templates" / "prometheus.yaml").read_text()
    local = (MONITORING / "rules.yml").read_text()
    names = r"- alert: (\w+)"

    assert re.findall(names, local) == re.findall(names, chart)
    # One block per alert: two alerts may share a limit, so each is checked on its own.
    blocks = dict(re.findall(r"- alert: (\w+)\n(.*?)(?=- alert: |\Z)", local, re.DOTALL))
    limits = {
        "PmmErrorRatio": "errorRatio",
        "PmmLatency": "latencySeconds",
        "PmmInputDrift": "driftPsi",
    }
    for alert, key in limits.items():
        limit = re.search(rf"^  {key}: ([0-9.]+)$", values, re.MULTILINE)
        assert limit is not None
        assert re.search(rf"> {re.escape(limit[1])}\n", blocks[alert]), alert


def test_dashboard_queries_only_metrics_the_api_exports() -> None:
    """A renamed metric would leave a panel silently empty."""
    dashboard = (CHART / "dashboards" / "pmm.json").read_text()
    api = (ROOT / "src" / "pmm" / "api.py").read_text()
    used = set(re.findall(r"pmm_[a-z_]+", dashboard))

    assert used
    for metric in used:
        base = re.sub(r"_(total|bucket)$", "", metric)
        assert f'"{base}"' in api, metric


def test_local_stack_uses_the_prometheus_of_the_chart() -> None:
    values = (CHART / "values.yaml").read_text()
    image = re.search(r"^  image: (prom/prometheus:\S+)$", values, re.MULTILINE)

    assert image is not None
    assert image[1] in (MONITORING / "compose.yaml").read_text()
