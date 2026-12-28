import json
from pathlib import Path

import httpx
import pytest

from pmm import loadtest


def test_summarize_reports_throughput_and_percentiles() -> None:
    level = loadtest.summarize(4, [0.010] * 90 + [0.100] * 10, errors=2, elapsed=2.0)

    assert (level.requests, level.errors, level.requests_per_second) == (100, 2, 50.0)
    assert (level.p50_ms, level.p95_ms) == (10.0, 100.0)


def test_a_level_without_a_success_is_an_error() -> None:
    with pytest.raises(ValueError, match="no request succeeded"):
        loadtest.summarize(1, [], errors=3, elapsed=1.0)


def test_run_level_counts_failed_answers_as_errors() -> None:
    statuses = iter([200, 503])

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses, 200))

    def client() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(answer), base_url="http://test")

    level = loadtest.run_level(client, concurrency=1, duration=0.2)

    assert level.errors == 1
    assert level.requests > 0


def test_results_keep_the_conditions_of_the_run(tmp_path: Path) -> None:
    level = loadtest.summarize(1, [0.02], errors=0, elapsed=1.0)

    summary, markdown = loadtest.write([level], 20.0, "one CPU", tmp_path)

    assert json.loads(summary.read_text())["conditions"]["note"] == "one CPU"
    assert "| 1 | 1.0 | 20.0 |" in markdown.read_text()
