"""Command line: ``pmm download|train|export|fetch|report|serve|drift|evaluate|loadtest``."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pmm.bundle import Bundle

DATA = Path("data")
BUNDLE = Path("bundle")
TRACKING = "sqlite:///mlflow.db"
RESULTS = Path("results")
DOCS = Path("docs")
# 1 is a failed command and 2 a usage error. 3 means the check ran and found something, a drift
# alert or a weaker model, so a scheduled job can tell that apart.
EXIT_FINDING = 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pmm", description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="dataset directory")
    parser.add_argument("--tracking-uri", default=TRACKING, help="MLflow tracking and registry")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="download AI4I 2020 and check its SHA-256")
    train_cmd = sub.add_parser("train", help="train the candidates, register and promote the best")
    train_cmd.add_argument("--seed", type=int, default=0)
    export_cmd = sub.add_parser("export", help="write the champion as a serving bundle")
    export_cmd.add_argument("--out", type=Path, default=BUNDLE)
    fetch_cmd = sub.add_parser("fetch", help="download the published bundle, check its SHA-256")
    fetch_cmd.add_argument("--out", type=Path, default=BUNDLE)
    report_cmd = sub.add_parser("report", help="evaluate the bundle, write tables and figures")
    report_cmd.add_argument("--bundle", type=Path, default=BUNDLE)
    report_cmd.add_argument("--out", type=Path, default=DOCS, help="directory of the figures")
    report_cmd.add_argument("--no-figures", action="store_true", help="only tables and JSON")
    serve_cmd = sub.add_parser("serve", help="serve a bundle over HTTP")
    serve_cmd.add_argument("--bundle", type=Path, default=BUNDLE)
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)
    drift_cmd = sub.add_parser(
        "drift",
        help="PSI of a CSV of readings against the training data",
        description=f"Exit status {EXIT_FINDING} if any input raises an alert.",
    )
    drift_cmd.add_argument("csv", type=Path)
    drift_cmd.add_argument("--bundle", type=Path, default=BUNDLE)
    evaluate_cmd = sub.add_parser(
        "evaluate",
        help="precision and recall on labelled readings against the test metrics",
        description=f"Exit status {EXIT_FINDING} if precision or recall is below the test value.",
    )
    evaluate_cmd.add_argument("csv", type=Path, help="readings with a failure column (0 or 1)")
    evaluate_cmd.add_argument("--bundle", type=Path, default=BUNDLE)
    load_cmd = sub.add_parser(
        "loadtest",
        help="throughput and latency of /predict of a running API",
        description="The API key, if the server needs one, comes from PMM_API_KEY.",
    )
    load_cmd.add_argument("--url", default="http://127.0.0.1:8000")
    load_cmd.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    load_cmd.add_argument("--duration", type=float, default=20.0, help="seconds per level")
    load_cmd.add_argument("--note", default="", help="server setup, stored with the results")
    load_cmd.add_argument("--no-figures", action="store_true", help="only tables and JSON")
    return parser


def _load_bundle(directory: Path) -> "Bundle":
    """Load a bundle; one of an older version ends the command with what to do."""
    from pmm import bundle

    try:
        return bundle.load(directory)
    except bundle.BundleError as error:
        raise SystemExit(str(error)) from error


def _download(command: str, directory: Path) -> None:
    """Download the dataset or the published bundle; a failure ends with its reason."""
    import httpx

    from pmm import data, release
    from pmm.bundle import BundleError

    load = data.download if command == "download" else release.fetch
    try:
        print(load(directory))
    except (data.DatasetError, BundleError, httpx.HTTPError) as error:
        raise SystemExit(f"{command} failed: {error}") from error


def _drift(csv: Path, directory: Path) -> None:
    """Print the PSI of a batch of readings; exit with ``EXIT_FINDING`` on an alert."""
    from pmm import drift, outcomes
    from pmm.data import DatasetError

    try:
        frame = outcomes.load_readings(csv)
    except DatasetError as error:
        raise SystemExit(str(error)) from error
    if len(frame) < drift.MIN_BATCH:
        raise SystemExit(f"drift needs at least {drift.MIN_BATCH} readings, got {len(frame)}")
    items = drift.report(_load_bundle(directory).metadata.reference, frame)
    for item in items:
        print(f"{item.feature:<22} PSI {item.psi:.4f}  {item.level}")
    if any(item.level == "alert" for item in items):
        raise SystemExit(EXIT_FINDING)


def _evaluate(csv: Path, directory: Path) -> None:
    """Print how the bundle does on labelled readings; exit with ``EXIT_FINDING`` if worse."""
    from pmm import outcomes
    from pmm.data import DatasetError

    try:
        frame = outcomes.load(csv)
    except DatasetError as error:
        raise SystemExit(str(error)) from error
    served = _load_bundle(directory)
    comparison = outcomes.compare(served, frame)
    print(
        f"{len(frame)} readings, model version {served.metadata.version}, "
        f"threshold {served.metadata.threshold:.3f}"
    )
    print(outcomes.table(comparison))
    if any(metric.below for metric in comparison.metrics):
        raise SystemExit(EXIT_FINDING)


def _loadtest(args: argparse.Namespace) -> None:
    """Measure a running API; write the table and the figure."""
    import httpx

    from pmm import loadtest

    key = os.environ.get("PMM_API_KEY")
    headers = {"X-API-Key": key} if key else {}

    def client() -> httpx.Client:
        return httpx.Client(base_url=args.url, headers=headers, timeout=30)

    if min(args.concurrency) < 1:
        raise SystemExit("--concurrency needs positive numbers")
    hint = f"is the API running at {args.url}, and is PMM_API_KEY right?"
    try:
        # Warm up, so that the first level does not pay for imports and connections.
        loadtest.run_level(client, 1, min(args.duration, 3.0))
    except ValueError as error:
        raise SystemExit(f"{error}; {hint}") from error
    levels = []
    for concurrency in args.concurrency:
        try:
            levels.append(loadtest.run_level(client, concurrency, args.duration))
        except ValueError as error:
            # An overloaded level must not discard the levels that were measured.
            print(f"{error}; level left out", file=sys.stderr)
    if not levels:
        raise SystemExit(f"no level could be measured; {hint}")
    print(loadtest.table(levels))
    for path in loadtest.write(levels, args.duration, args.note, RESULTS):
        print(path)
    if not args.no_figures:
        from pmm import figures

        figures.render_loadtest(levels, DOCS)


def main(argv: list[str] | None = None) -> None:
    """Run one command."""
    args = _parser().parse_args(argv)

    # Imports per command, so serving needs neither MLflow nor the training code.
    if args.command == "download":
        _download(args.command, args.data)
    elif args.command in {"train", "export"}:
        from pmm import train
        from pmm.data import CSV_NAME, load, split

        # The split stays fixed, so validation scores of different seeds compare.
        splits = split(load(args.data / CSV_NAME))
        if args.command == "train":
            outcome = train.run(splits, args.tracking_uri, seed=args.seed)
            RESULTS.mkdir(exist_ok=True)
            result = {
                "validation": {c.name: c.val.to_dict() for c in outcome.candidates},
                "registered": {
                    "candidate": outcome.best.name,
                    "version": outcome.version,
                },
                "test": outcome.test.to_dict(),
            }
            (RESULTS / "training.json").write_text(json.dumps(result, indent=2) + "\n")
            print(f"test of {outcome.best.name}: {outcome.test.to_dict()}")
        else:
            print(train.export(args.tracking_uri, splits, args.out))
    elif args.command == "fetch":
        _download(args.command, args.out)
    elif args.command == "report":
        from pmm import report
        from pmm.data import CSV_NAME, load

        served = _load_bundle(args.bundle)
        evaluation = report.evaluate(load(args.data / CSV_NAME, with_modes=True), served)
        evaluation.latency = report.latency(served, load(args.data / CSV_NAME))
        for path in report.write(evaluation, RESULTS):
            print(path)
        if not args.no_figures:
            from pmm import figures

            print(f"{len(figures.render(evaluation, args.out))} figures in {args.out}")
    elif args.command == "serve":
        import uvicorn

        from pmm.api import create_app

        # The API logs one JSON line per request; uvicorn's own access log would repeat it.
        level = os.environ.get("PMM_LOG_LEVEL", "INFO").upper()
        logging.basicConfig(level=level, format="%(message)s")
        # The key comes from the environment, never from an argument that shows up in `ps`.
        app = create_app(_load_bundle(args.bundle), api_key=os.environ.get("PMM_API_KEY") or None)
        uvicorn.run(app, host=args.host, port=args.port, access_log=False)
    elif args.command == "loadtest":
        _loadtest(args)
    elif args.command == "drift":
        _drift(args.csv, args.bundle)
    elif args.command == "evaluate":
        _evaluate(args.csv, args.bundle)
