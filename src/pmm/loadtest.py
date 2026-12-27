"""Load test of a running API: throughput and latency of ``/predict`` under concurrency.

Each level is a closed loop: ``concurrency`` clients send one request after the other for a fixed
time. The times are measured by the client, so they include the network and the queue in the server.
"""

import json
import os
import platform
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import numpy as np

# One invented machine state; the content does not change what a request costs.
READING = {
    "type": "M",
    "air_temp_k": 300.0,
    "process_temp_k": 310.0,
    "rotational_speed_rpm": 1500.0,
    "torque_nm": 40.0,
    "tool_wear_min": 100.0,
}


@dataclass(frozen=True)
class Level:
    """Result of one concurrency level."""

    concurrency: int
    requests: int
    errors: int
    requests_per_second: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


def summarize(concurrency: int, seconds: Sequence[float], errors: int, elapsed: float) -> Level:
    """Throughput and latency percentiles of the successful requests of one level.

    Raises:
        ValueError: If no request succeeded, so there is nothing to measure.
    """
    if not seconds:
        raise ValueError(f"no request succeeded at concurrency {concurrency}")
    p50, p95, p99 = np.percentile(np.asarray(seconds) * 1000, [50, 95, 99])
    return Level(
        concurrency=concurrency,
        requests=len(seconds),
        errors=errors,
        requests_per_second=round(len(seconds) / elapsed, 1),
        p50_ms=round(float(p50), 1),
        p95_ms=round(float(p95), 1),
        p99_ms=round(float(p99), 1),
    )


def run_level(client_of: Callable[[], httpx.Client], concurrency: int, duration: float) -> Level:
    """Send requests from ``concurrency`` clients for ``duration`` seconds.

    The clients are built before the clock starts, so their setup is not part of the result.
    """
    seconds: list[float] = []
    errors = 0
    lock = threading.Lock()
    body = {"readings": [READING]}

    def loop(client: httpx.Client, deadline: float) -> None:
        nonlocal errors
        while time.perf_counter() < deadline:
            sent = time.perf_counter()
            try:
                ok = client.post("/predict", json=body).status_code == 200
            except httpx.HTTPError:
                ok = False
            taken = time.perf_counter() - sent
            with lock:
                if ok:
                    seconds.append(taken)
                else:
                    errors += 1

    clients = [client_of() for _ in range(concurrency)]
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            started = time.perf_counter()
            list(pool.map(loop, clients, [started + duration] * concurrency))
        elapsed = time.perf_counter() - started
    finally:
        for client in clients:
            client.close()
    return summarize(concurrency, seconds, errors, elapsed)


def table(levels: Sequence[Level]) -> str:
    """The levels as a Markdown table."""
    rows = [
        "| Concurrent clients | Requests/s | p50 ms | p95 ms | p99 ms | Errors |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows += [
        f"| {x.concurrency} | {x.requests_per_second:.1f} | {x.p50_ms:.1f} | {x.p95_ms:.1f} "
        f"| {x.p99_ms:.1f} | {x.errors} |"
        for x in levels
    ]
    return "\n".join(rows) + "\n"


def write(levels: Sequence[Level], duration: float, note: str, directory: Path) -> list[Path]:
    """Write ``loadtest.json`` and ``loadtest.md`` with the conditions of the run."""
    directory.mkdir(parents=True, exist_ok=True)
    conditions = {
        "note": note,
        "seconds_per_level": duration,
        "client_cpus": os.cpu_count(),
        "client_platform": platform.system(),
    }
    summary = directory / "loadtest.json"
    summary.write_text(
        json.dumps({"conditions": conditions, "levels": [asdict(x) for x in levels]}, indent=2)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    markdown = directory / "loadtest.md"
    markdown.write_text(table(levels), encoding="utf-8", newline="\n")
    return [summary, markdown]
