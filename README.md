<div align="center">

# Predictive Maintenance MLOps

**From a pinned dataset to a monitored API: the whole lifecycle of a small model.**

[![CI](https://github.com/BenBotsch/PredictiveMaintenanceMLOps/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BenBotsch/PredictiveMaintenanceMLOps/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/tag/BenBotsch/PredictiveMaintenanceMLOps?label=release&sort=semver&filter=v*)](https://github.com/BenBotsch/PredictiveMaintenanceMLOps/releases)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![scikit-learn models](https://img.shields.io/badge/scikit--learn-models-f7931e?logo=scikitlearn&logoColor=white)
![MLflow registry](https://img.shields.io/badge/MLflow-registry-0194e2?logo=mlflow&logoColor=white)
![FastAPI API](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Docker image](https://img.shields.io/badge/Docker-image-2496ed?logo=docker&logoColor=white)
![Prometheus metrics](https://img.shields.io/badge/Prometheus-metrics-e6522c?logo=prometheus&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Case study](https://portfolio.bennybotsch.workers.dev/en/projects/predictive-maintenance-mlops/) · [Model card](docs/model_card.md) · [All tables](results/tables.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/banner-dark.svg">
  <img src="docs/readme/banner.svg" alt="Five steps: pin the UCI archive with SHA-256, train with MLflow runs and one champion, export one bundle without pickle, serve it with FastAPI in Docker, monitor drift, alerts and outcomes.">
</picture>

</div>

Predicts machine failures in milling operations on the AI4I 2020 dataset and carries the model
through the whole lifecycle: a pinned dataset, tracked training runs, a model registry with a
promotion rule, an exported serving bundle, an HTTP API with Prometheus metrics and structured logs
in a container, a drift check on incoming readings, a comparison with labelled outcomes and a
reproducible report with every figure and table below. The model is deliberately simple; the point
is the path around it.

The case study with context and results is on [my portfolio](https://portfolio.bennybotsch.workers.dev/en/projects/predictive-maintenance-mlops/).
To build the same path around your own data, start from
[MLOpsTemplate](https://github.com/BenBotsch/MLOpsTemplate).

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
  - [Design decisions](#design-decisions)
- [Installation](#installation)
- [Usage](#usage)
  - [Train your own model](#train-your-own-model) ·
    [Serve the published model](#serve-the-published-model)
- [Results](#results)
  - [Model selection](#model-selection) ·
    [Test metrics with uncertainty](#test-metrics-with-uncertainty) ·
    [Errors at the served threshold](#errors-at-the-served-threshold) ·
    [Which failures are found](#which-failures-are-found) ·
    [What the model uses](#what-the-model-uses) · [Drift](#drift) · [Load test](#load-test)
- [Operation](#operation)
  - [Operating the API](#operating-the-api) · [Monitoring](#monitoring) ·
    [Observability](#observability) · [Performance on labelled data](#performance-on-labelled-data) ·
    [Publishing a model](#publishing-a-model)
- [Deployment](#deployment)
  - [Kubernetes](#kubernetes) · [AWS](#aws)
- [Limits](#limits)
- [Project layout](#project-layout)
- [Development](#development)
- [Data and citation](#data-and-citation)
- [License](#license)

## Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/card-dark.png">
  <img alt="Test PR-AUC 0.88 (95% interval 0.80 to 0.95), 37 of 51 failures found with 2 false alarms on 1,500 unseen operations, drift alert at PSI 0.59 for a torque sensor shifted by 8 Nm." src="docs/figures/card.png">
</picture>

| Question | Answered by |
| --- | --- |
| Will this milling operation fail? | `POST /predict` with one or many readings |
| Do the incoming readings still look like the training data? | `POST /drift`, `pmm drift`, alert `PmmInputDrift` |
| Is the model still as good, once outcomes are known? | `pmm evaluate` |
| Is the service up, fast and free of errors? | Prometheus, Grafana, alerts, `pmm loadtest` |
| How do I run it elsewhere? | Docker, Helm, Terraform, an offline package |

The data is synthetic, so this shows the path to production and not a model for a real machine.

## How it works

<p><strong>From pinned data to a monitored API.</strong> Training writes to MLflow, serving reads only the exported bundle.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/pipeline.en-dark.svg">
  <img src="docs/figures/page/pipeline.en.svg" alt="Training lane from pinned data through MLflow runs and registry to an exported bundle, serving lane where a FastAPI container loads only the bundle.">
</picture>

The two halves share exactly one artefact, the bundle. Training needs MLflow and the data; serving
needs neither, so the image stays small and a broken tracking server cannot take the API down.

```mermaid
flowchart LR
    A[UCI archive] -->|SHA-256| B[pmm train]
    B -->|4 runs| C[(MLflow registry)]
    C -->|alias champion| D[pmm export]
    D --> E[bundle/: model, threshold, metrics, drift reference]
    E -->|published by hand| R[(GitHub release)]
    R -->|pmm fetch, SHA-256| E
    E --> F[pmm serve / Docker]
    E --> G[pmm report]
    F --> H["/predict /drift /metrics"]
    G --> I[results/ and docs/figures/]
```

Each step is one command:

```text
pmm download   UCI archive, checked against a pinned SHA-256
pmm train      4 candidates as MLflow runs; best by validation PR-AUC is registered
               and gets the alias "champion" only if it is at least as good as the current one
pmm export     champion + threshold + drift reference -> bundle/ (skops, no pickle)
pmm fetch      the published bundle instead of an own training, checked against a pinned SHA-256
pmm report     evaluation of the bundle -> results/ (JSON, Markdown tables), docs/ (figures)
pmm serve      FastAPI on bundle/: /predict, /drift, /metadata, /health, /ready, /metrics
pmm evaluate   precision and recall on labelled readings against the test metrics
pmm loadtest   requests per second and latency percentiles of a running API
docker build   serving image without MLflow, matplotlib and training data
```

### Design decisions

- **Serving without MLflow.** MLflow is in the `train` dependency group, the figure tools in `report`.
  The image installs only the main dependencies and reads the bundle: model, threshold, test
  metrics with the counts behind them, library versions and drift reference.
- **Library versions travel with the model.** The bundle records the scikit-learn that fitted the
  model and the numpy and skops that wrote the file. Loading it with other versions logs a
  `library_mismatch` warning. A bundle from before these fields is rejected; `pmm export`
  writes a new one.
- **A bundle is whole or rejected.** Each file is written next to its target and then renamed, and
  the metadata holds the SHA-256 of the model file. Loading refuses a model that does not match.
- **skops instead of pickle.** Loading a bundle runs no code beyond an explicit list of trusted
  types (the feature function and the boosting trees).
- **Promotion by rule, not by hand.** A worse retraining is registered but does not move the
  alias, so serving never silently gets worse. A test retrains on noisy data to check that.
- **Strict input validation.** Unknown fields, impossible values and `/predict` batches over 1,000
  readings are rejected with 422.
- **Report from the bundle.** `pmm report` evaluates exactly what is served, not the training run,
  and reproduces the test metrics in the bundle to the last digit.
- **Figures as code.** Every image is rendered from the report data with
  [FigureKit](https://github.com/BenBotsch/FigureKit), the figure style of all my projects: a light
  and a dark theme as transparent SVG and PNG, with colours checked for colour-vision deficiencies.
  A new training run updates them with one command, and CI checks them with `figkit check`.

## Installation

You need Git, [uv](https://docs.astral.sh/uv/) and, for the container, Docker.

```sh
git clone https://github.com/BenBotsch/PredictiveMaintenanceMLOps.git
cd PredictiveMaintenanceMLOps
uv sync
```

## Usage

### Train your own model

```sh
uv run pmm download
uv run pmm train          # MLflow tracking and registry in mlflow.db
uv run pmm export         # writes bundle/
uv run pmm report         # writes results/ and docs/figures/
uv run pmm serve          # http://127.0.0.1:8000/docs
```

Inspect the runs with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`. A second
`pmm train` registers a new version and keeps the champion unless the new one is at least as good.
`pmm report --no-figures` writes only the JSON and Markdown results. `pmm drift <csv>` and
`pmm evaluate <csv>` check later readings against the exported bundle.

### Serve the published model

To serve the published model without training, `uv run pmm fetch` replaces the download, training
and export: it loads the bundle from the [model release](#publishing-a-model) into `bundle/`.

```sh
docker build -t pmm .
docker run --rm -p 8000:8000 pmm
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"readings": [{"type": "L", "air_temp_k": 302.0, "process_temp_k": 310.5,
       "rotational_speed_rpm": 1300, "torque_nm": 68.0, "tool_wear_min": 220}]}'
curl -s http://127.0.0.1:8000/metrics | grep pmm_
```

```json
{"model_version": "2", "threshold": 0.781,
 "predictions": [{"failure_probability": 0.999906, "failure": true}]}
```

## Results

Stratified split 70/15/15 with seed 0; the test split has 1,500 rows, 51 of them failures (3.4 %).
The threshold is the one with the best F1 on validation. The test split is scored once, for the
registered model only. All numbers below are produced by `pmm report` from the exported bundle and
are stored in [results/report.json](results/report.json) and
[results/tables.md](results/tables.md); the training run itself is in
[results/training.json](results/training.json).

### Model selection

<p><strong>Boosted trees with physics features win on validation.</strong> Interpolated precision per candidate, the highest PR-AUC is registered.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/pr-curves.en-dark.svg">
  <img src="docs/figures/page/pr-curves.en.svg" alt="Precision-recall curves of four candidates on validation data. Boosting + features is highest with PR-AUC 0.859, the logistic models are dashed and dotted.">
</picture>

| Candidate | Val PR-AUC | Val F1 |
| --- | ---: | ---: |
| Logistic regression | 0.421 | 0.473 |
| Logistic regression + features | 0.394 | 0.436 |
| Gradient boosting | 0.775 | 0.758 |
| **Gradient boosting + features** | **0.859** | **0.832** |

The features are mechanical power (torque times angular speed), the gap between process and air
temperature, and torque times tool wear. They help the trees a lot and the linear model not at
all: the failures sit inside or outside bands of these quantities, which a single weighted sum
cannot express.

### Test metrics with uncertainty

<p><strong>Test metrics with 95% bootstrap intervals.</strong> 1,500 unseen rows with only 51 failures, so the intervals are wide.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/test-metrics.en-dark.svg">
  <img src="docs/figures/page/test-metrics.en.svg" alt="Five test metrics with 95% bootstrap intervals: PR-AUC 0.882, ROC-AUC 0.973, Precision 0.949, Recall 0.725, F1 0.822.">
</picture>

| Metric | Test | 95 % interval |
| --- | ---: | ---: |
| PR-AUC | 0.882 | 0.803–0.952 |
| ROC-AUC | 0.973 | 0.943–0.994 |
| Precision | 0.949 | 0.868–1.000 |
| Recall | 0.725 | 0.608–0.843 |
| F1 | 0.822 | 0.736–0.896 |

With 51 failures, one failure more or less moves recall by two points. The intervals come from
1,000 bootstrap resamples drawn within each class, so every resample keeps all 51 failures and the
PR-AUC stays defined. Recall is the least certain number: anything between about 61 % and 84 % is
compatible with this test split.

### Errors at the served threshold

<p><strong>37 of 51 failures found, 2 false alarms.</strong> Test split at threshold 0.781, chosen on validation data.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/confusion.en-dark.svg">
  <img src="docs/figures/page/confusion.en.svg" alt="Confusion matrix on 1,500 test operations: 37 failures found, 14 missed, 2 false alarms, 1,447 correct negatives.">
</picture>

At threshold 0.781 the model finds 37 of 51 failures and raises 2 false alarms among 1,449 normal
operations. Missed failures (14) outnumber false alarms by seven to one, which is the right
direction to tune if a missed failure is cheap and an unnecessary stop is expensive, and the wrong
one otherwise.

<p><strong>The threshold trades missed failures against false alarms.</strong> Validation split, serving uses the threshold with the highest F1.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/threshold.en-dark.svg">
  <img src="docs/figures/page/threshold.en.svg" alt="Precision, recall and F1 over the decision threshold. F1 is flat over a wide range, the served threshold 0.781 is marked with precision 0.97, recall 0.73 and F1 0.83.">
</picture>

F1 is nearly flat between 0.1 and 0.95, so the choice of threshold is a business decision rather
than a statistical one: a lower threshold finds a few more failures and pays with clearly more false
alarms. The threshold is stored next to the model in the bundle, not inside it, so moving it
would not need a new model.

### Which failures are found

<p><strong>Rule-based failures are found, tool wear mostly is not.</strong> Share of test failures flagged per mode, with 95% Wilson interval.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/failure-modes.en-dark.svg">
  <img src="docs/figures/page/failure-modes.en.svg" alt="Recall by failure mode with 95% Wilson intervals: tool wear 1 of 4, heat dissipation 13 of 13, power 11 of 18, overstrain 16 of 18, no random failure in the test split, no mode recorded 0 of 2.">
</picture>

| Failure mode | Detected | Recall |
| --- | ---: | ---: |
| Tool wear (TWF) | 1 of 4 | 25% |
| Heat dissipation (HDF) | 13 of 13 | 100% |
| Power (PWF) | 11 of 18 | 61% |
| Overstrain (OSF) | 16 of 18 | 89% |
| Random (RNF) | 0 of 0 | n/a |
| No mode recorded | 0 of 2 | 0% |

The mode columns are read only for this analysis; they never reach the model. Failures from a
clear physical rule (heat dissipation, overstrain) are found almost completely. Tool wear failures
happen at a random wear time between 200 and 240 minutes, so the inputs cannot tell when; the model
finds one of four. One
failure can have several modes, so the rows add up to more than 51. The test split contains no
random failure (RNF), and two failures have no mode recorded at all; neither is predictable from
the inputs.

### What the model uses

<p><strong>Torque carries the most signal.</strong> Drop in test PR-AUC when one input is shuffled (mean ± sd over 10 repeats).</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/importance.en-dark.svg">
  <img src="docs/figures/page/importance.en.svg" alt="Permutation importance as drop in test PR-AUC: torque 0.77; rotational speed 0.49; air temperature 0.48; process temperature 0.35; tool wear 0.34; product type 0.04.">
</picture>

| Input | PR-AUC drop when shuffled |
| --- | ---: |
| `torque_nm` | 0.768 ± 0.014 |
| `rotational_speed_rpm` | 0.495 ± 0.037 |
| `air_temp_k` | 0.479 ± 0.044 |
| `process_temp_k` | 0.347 ± 0.030 |
| `tool_wear_min` | 0.338 ± 0.050 |
| `type` | 0.040 ± 0.017 |

Permutation importance on the raw inputs, so each shuffled column also breaks the features derived
from it. Torque enters both power and the product of wear and torque, which decides overstrain;
that is why it matters most. The
product type changes the overstrain limit only slightly and contributes almost nothing.

### Drift

<p><strong>A miscalibrated torque sensor raises a drift alert.</strong> Population stability index per input against the training data, log scale.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/drift.en-dark.svg">
  <img src="docs/figures/page/drift.en.svg" alt="Population stability index per input on a log scale with warn and alert zones: at most 0.008 on test data, 0.59 for torque after a sensor offset of 8 Nm, inside the alert zone.">
</picture>

The bundle keeps the decile edges of every numeric feature in the training data. `/drift` and
`pmm drift <csv>` compare a batch of at least 500 readings against them with the population
stability index: below 0.1 is ok, from 0.1 a warning, from 0.25 an alert. On the test split every
feature stays below 0.01; adding 8 Nm to every torque reading, as a miscalibrated sensor would,
gives a PSI of 0.59 for torque and an alert, while the other features stay unchanged.

The CSV for `pmm drift` needs the six columns of a reading; further columns are ignored. Like
`/drift`, the command stops at a reading that the API would reject. It exits with status 3 if any
input raises an alert, and with 0 for warnings only, so a scheduled job can react. Time-ordered
readings can raise alerts without any fault (see below).

The minimum batch size comes from sampling noise. Without any drift, a batch of n readings has an
expected PSI of about 9 · (1/n + 1/N) against the ten bins of N training rows. For 100 readings
that is 0.091, almost the warning threshold, and random batches of 100 unseen rows warned for at
least one feature in 91% of 1,000 trials; batches of 500 never did.

The reference is a random sample of the training rows, so it fits batches that are random samples
too. Readings in time order are different: in AI4I, air and process temperature follow a random
walk, and five blocks of 1,000 consecutive rows in file order, one every 2,000 rows, each raised an
alert for them, although all their values lie inside the training range. Such inputs need longer
windows or a range check instead.

The check only sees the inputs. Whether the model still predicts well needs labels.

### Load test

```sh
uv run pmm loadtest --url http://127.0.0.1:8000 --note "how the server was set up"
```

Each level is a closed loop with 1, 4, 16 and 64 clients. The command writes requests per second and
p50, p95 and p99 as seen by the client to `results/loadtest.json` and `.md`, and draws
`docs/figures/loadtest.svg`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/loadtest-dark.svg">
  <img src="docs/figures/loadtest.svg" alt="Throughput stays near 90 requests per second from 4 to 64 clients while the p95 latency grows from 58 to 807 milliseconds.">
</picture>

| Concurrent clients | Requests/s | p50 ms | p95 ms | p99 ms | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 122.5 | 7.8 | 10.3 | 14.6 | 0 |
| 4 | 93.0 | 42.2 | 58.2 | 70.9 | 0 |
| 16 | 94.9 | 169.0 | 207.7 | 240.1 | 0 |
| 64 | 90.9 | 705.0 | 807.2 | 857.1 | 0 |

Measured on a developer machine with the API container limited to one CPU and 512 MB, one reading
per request and the client on the same machine, 30 s per level. A single client gets 122 requests per
second; with 4 and more clients the one CPU serves about 90 and the rest waits in the queue, so p95 passes the 250 ms of the latency alert somewhere
between 16 and 64 clients. These numbers describe this setup, not a cluster.

## Operation

### Operating the API

- `PMM_API_KEY`: if set, `/predict`, `/drift`, `/metadata` and `/metrics` need the key in the
  `X-API-Key` header; without it the API is open. `/health` (process is up) and `/ready` (the model
  can score a reading, else 503) never need a key, so probes work. A Prometheus scraper has to send
  the header too. TLS and rate limiting belong to a reverse proxy in front of the container.
- Request bodies over 2 MiB get 413; `/drift` takes up to 10,000 readings per request.
- `PMM_LOG_LEVEL` sets the log level (default `INFO`).

```sh
docker run --rm -p 8000:8000 -e PMM_API_KEY=change-me pmm
```

### Monitoring

One command starts the API (limited to one CPU) with Prometheus and Grafana. The dashboard shows
request rate, latency percentiles, the share of 5xx answers, drift per input, predicted failures
and the firing alerts.

```sh
uv run pmm fetch     # or pmm export for your own model
docker compose -f deploy/monitoring/compose.yaml up --build   # set PMM_PORT if 8000 is taken
```

Grafana is at <http://127.0.0.1:3000>, Prometheus at <http://127.0.0.1:9090>.

![Grafana dashboard with request rate, latency percentiles, 5xx share, drift per input, scored readings and three alerts that fired one after the other](docs/screenshots/grafana.png)

The screenshot is from a local run in which three alerts were provoked one after the other: latency
during a load test, input drift after torque readings were raised by 8 Nm, and the API being
stopped.

| Alert | Fires when | In the cluster after | Locally after |
| --- | --- | --- | --- |
| `PmmDown` | fewer instances up than wanted | 2 min | 30 s |
| `PmmErrorRatio` | more than 5 % of answers are 5xx over 5 min | 5 min | 5 min |
| `PmmLatency` | p95 of `/predict` over 5 min is above 250 ms | 5 min | 5 min |
| `PmmInputDrift` | PSI of an input is above 0.25 | at once | at once |

No alert is sent anywhere: there is no Alertmanager, the alerts show in Prometheus and on the
dashboard. The Helm chart ships the same rules and puts the dashboard into a ConfigMap for a Grafana
that already runs in the cluster.
Its panels need a data source with the UID `prometheus` that scrapes the API as `job="pmm"`, as the
chart's own Prometheus does; with another setup, adjust those two or the panels stay empty.

### Observability

The API exposes Prometheus metrics at `/metrics` and writes one JSON line per request, including
requests that end in a 500.

| Metric | Type | Meaning |
| --- | --- | --- |
| `pmm_requests_total` | counter | requests by method (`other` if not a standard one), route template and status |
| `pmm_request_duration_seconds` | histogram | latency by route |
| `pmm_readings_scored_total` | counter | readings scored by `/predict` |
| `pmm_failures_predicted_total` | counter | readings above the threshold |
| `pmm_drift_psi` | gauge | PSI per feature of the last `/drift` batch |
| `pmm_model_info` | info | name, version and MLflow run of the served model |

```json
{"event": "request", "request_id": "3f2c9a…", "method": "POST", "route": "/predict", "status": 200, "duration_ms": 11.8}
```

Routes are logged and labelled by their template, never by the raw path, so unknown URLs cannot
blow up the label set. A client's `X-Request-ID` is passed through if it is 1 to 64 characters of
`A-Z a-z 0-9 - _ .`, otherwise the API generates one; either way it comes back in the response
header. Readings and predictions are never logged.

Measured in-process with `TestClient` on the development machine (50 repeats):

| Batch | Median | p95 |
| ---: | ---: | ---: |
| 1 | 15.1 ms | 18.0 ms |
| 1,000 | 27.2 ms | 35.0 ms |

Scoring 1,000 readings takes only about twice as long as scoring one, so the fixed cost per
request dominates; clients should send batches.

### Performance on labelled data

`pmm evaluate <csv>` scores readings for which it is known whether the machine failed. The CSV has
the columns that `pmm drift` reads plus `failure` with 0 or 1; further columns are ignored, and a
reading that the API would reject stops the run. The command counts hits, misses and false alarms
at the served threshold and puts precision, recall, F1, PR-AUC and ROC-AUC next to the test
metrics in the bundle, precision and recall with a 95 % Wilson interval on both sides. The test split with every torque reading raised by 8 Nm gives:

```text
1500 readings, model version 2, threshold 0.781
failures found 40, missed 11, false alarms 107, correctly passed 1342

metric       here  95 % interval    test  95 % interval
precision  0.2721  0.207-0.349    0.9487  0.831-0.986    below
recall     0.7843  0.654-0.875    0.7255  0.591-0.829
f1         0.4040                 0.8222
pr_auc     0.5188                 0.8821
roc_auc    0.9323                 0.9730
```

Precision or recall is `below` when it falls short of the test value by more than the uncertainty
of both explains: the upper limit of the 95 % interval of their difference is under zero
(Newcombe's method, built from the two Wilson intervals). The exit status is then 3, so a
scheduled job can react; an unusable file gives 1. Exit status 0 means only that nothing was shown
to be worse. With few failures the intervals are wide, and a metric with nothing to count is `n/a`.

The 51 failures of the test split limit what this check can show. However many new readings there
are, recall counts as below only under about 0.59, against 0.73 on the test split.

Read the result with these limits:

- Label every reading of a period, not only the flagged ones. Failures on readings that nobody
  checked would be missing, and recall would look better than it is.
- A flag that leads to maintenance can prevent the failure, which then counts as a false alarm.
- The interval treats readings as independent. Several readings of the same breakdown are not, so
  it is narrower than it should be.

Collecting the labels and scheduling the run are up to the system around the model.

### Publishing a model

CI never trains on the real data. It fetches the bundle of a GitHub release whose version and
SHA-256 are pinned in `src/pmm/release.py`, so CI tests the same file that everyone else gets, and
a new model reaches it only through a commit. To publish the current champion:

1. Run `pmm train`, `pmm export` and `pmm report` locally and check the results. A training that
   does not beat the champion registers a version but does not change the exported one.
2. Put the version and the output of `sha256sum bundle/*` into `src/pmm/release.py` and commit it
   together with the regenerated results. A test compares the version with `results/report.json`.
3. Tag that commit and create the release before pushing the branch, because CI needs the files.
   `--latest=false` keeps the application release as the latest one:

   ```sh
   git tag model-v<version> && git push origin model-v<version>
   gh release create model-v<version> bundle/model.skops bundle/metadata.json \
     --verify-tag --latest=false --title "Model <version>" --notes "<what changed>"
   ```

Never replace the files of a model release; publish a new version instead.

## Deployment

### Kubernetes

`deploy/` installs the API on Kubernetes. Nothing here changes the serving image.

- `deploy/helm/pmm/` is a Helm chart: two API replicas, probes on `/health` and `/ready`, a
  non-root user with a read-only root file system, and the API key from an existing Secret
  (`--set apiKeySecret=<name>`, key `api-key`).
- With `prometheus.enabled` (the default) the chart also runs a Prometheus of a pinned version. It
  finds every API pod through a headless service, because each pod counts only its own requests.
  Alerts fire when fewer pods are up than the chart asks for, when more than 5 % of requests end in a 5xx, and when a feature's
  `pmm_drift_psi` passes the alert level of `pmm drift`.
  The gauge is set only when a pod answers `/drift` and stays until that pod restarts, so this
  alert can outlast the drift it reports. Prometheus keeps its data in the pod, so
  a restart loses it.
- `deploy/terraform/` creates the namespace and the Helm release in a cluster that already exists.
  `kube_context` has no default, so nothing is installed into the wrong cluster by accident.
- `deploy/offline/pack.sh <dir>` writes the images, the chart, an installer and checksums into one
  directory. `install.sh <kind cluster>` in that directory checks the sums and installs without
  network access.

```bash
uv run pmm fetch && docker build -t pmm:0.5.0 .
kind create cluster --name pmm && kind load docker-image pmm:0.5.0 --name pmm
helm install pmm deploy/helm/pmm --wait
kubectl port-forward svc/pmm-api 8000:8000
```

CI installs the chart into a kind cluster, sends a request and waits until Prometheus reports a
scraped target of each of the two pods as up.

### AWS

`deploy/aws/` describes the API as one Fargate service: an ECR repository, the service with a
health check on `/ready`, CloudWatch logs, an alarm on 5xx answers and one on the p95 latency of
`/predict`, and a monthly budget warning. The API key comes from an SSM parameter that you create
yourself, so it is not in the Terraform state.

```mermaid
flowchart LR
    image([Image]) --> ecr[(ECR)]
    ecr --> task[Fargate task, API]
    key[(SSM parameter)] --> task
    client([Client in allowed_cidr]) -->|HTTP 8000| task
    task --> logs[(CloudWatch logs)]
    logs --> alarms{{5xx and p95 alarms}}
    alarms --> mail([E-mail])
```

**State: validated, not applied.** `terraform validate` passes, but it has not created anything in an
AWS account yet. There is no load balancer and no TLS, so this is for trying the service, not for
production. A running task and its public address cost money; check the current prices first.

```bash
uv run pmm fetch && docker build --platform linux/amd64 -t pmm:0.5.0 .
export AWS_DEFAULT_REGION=eu-central-1                  # the region of the Terraform files
aws ssm put-parameter --name /pmm/api-key --type SecureString --value <key>
export TF_VAR_api_key_parameter_arn=$(aws ssm get-parameter --name /pmm/api-key \
  --query Parameter.ARN --output text)
export TF_VAR_allowed_cidr=<your address>/32 TF_VAR_alert_email=<mail address>
cd deploy/aws && terraform init
terraform apply -target=aws_ecr_repository.api          # the registry first
repo=$(terraform output -raw repository_url)
aws ecr get-login-password | docker login -u AWS --password-stdin "${repo%/*}"
docker tag pmm:0.5.0 "$repo:0.5.0" && docker push "$repo:0.5.0"
terraform apply
```

Confirm the subscription mail of SNS, or no alarm reaches you. The public address of the task:

```bash
task=$(aws ecs list-tasks --cluster pmm --query 'taskArns[0]' --output text)
eni=$(aws ecs describe-tasks --cluster pmm --tasks "$task" \
  --query "tasks[0].attachments[0].details[?name=='networkInterfaceId'].value" --output text)
aws ec2 describe-network-interfaces --network-interface-ids "$eni" \
  --query 'NetworkInterfaces[0].Association.PublicIp' --output text
```

When done, run `terraform destroy` and delete the parameter with
`aws ssm delete-parameter --name /pmm/api-key`.

## Limits

AI4I 2020 is synthetic. Its failures come from fixed rules on exactly the quantities the features
compute (power outside a band, a small temperature gap at low speed, wear times torque above a
limit), plus random failures that no input can predict. The gain from the features therefore shows
that the right physical quantities matter; it does not show how much they would help on a real
machine, where failure mechanisms are unknown, overlap and drift.

- The five failure-mode columns (TWF, HDF, PWF, OSF, RNF) are dropped before training, because they
  define the target. The report reads them only to break the test result down.
- 51 test failures are few. The intervals above are honest about that; differences of a few points
  between candidates or runs are within noise.
- The predicted probabilities are not calibrated: at 3.4 % prevalence almost every score is close
  to 0, so a reliability curve has nothing to show. Use the scores to rank and the threshold to
  decide, not as a probability of failure.
- Random and unlabelled failures set a ceiling on recall that no model on these inputs can pass.

The [model card](docs/model_card.md) sums up purpose, data, metrics and limits in one place.

## Project layout

```text
src/pmm/       data, model, train (MLflow), bundle, release, drift, outcomes, api, report,
               figures, cli
tests/         unit tests and an end-to-end test on invented data
results/       training run, report summary and Markdown tables
docs/          model card, figures for the README and the web (see docs/figures/README.md)
Dockerfile     serving image, non-root
deploy/        Helm chart with Prometheus, Terraform, offline bundle
.github/       CI: lint, types, tests with coverage; then the published model on the real data:
               drift and evaluate on the test split, requests against the running container and
               a vulnerability scan of the image; no training; Dependabot
```

## Development

```sh
uv run pytest --cov              # runs on invented data, no download needed
uv run pre-commit install        # Ruff, the formatter, mypy and figkit check on every commit
```

The rules for contributors and coding agents are in [AGENTS.md](AGENTS.md).

## Data and citation

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, licensed CC BY 4.0
(<https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset>). The data is
downloaded at run time and not part of this repository.

S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", Third
International Conference on Artificial Intelligence for Industries (AI4I), 2020.

## License

MIT, see [LICENSE](LICENSE).
