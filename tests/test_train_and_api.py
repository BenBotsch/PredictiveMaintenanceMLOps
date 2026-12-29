import json
import logging
import shutil
from pathlib import Path

import mlflow.artifacts
import mlflow.models
import pytest
import sklearn
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from pmm import bundle, drift, train
from pmm.api import create_app
from pmm.cli import main
from pmm.data import TARGET, Splits, split
from pmm.model import CANDIDATES
from tests.conftest import readings


@pytest.fixture
def tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    # MLflow writes artifacts relative to the working directory.
    monkeypatch.chdir(tmp_path)
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


def test_training_registers_the_best_candidate_and_promotes_it(
    splits: Splits, tracking: str
) -> None:
    outcome = train.run(splits, tracking, log=lambda _: None)

    assert len(outcome.candidates) == len(CANDIDATES)
    assert outcome.best.val.pr_auc == max(c.val.pr_auc for c in outcome.candidates)
    assert (outcome.version, outcome.promoted) == ("1", True)


def test_a_worse_retraining_keeps_the_champion(splits: Splits, tracking: str) -> None:
    train.run(splits, tracking, log=lambda _: None)
    noisy = Splits(
        splits.train.sample(frac=1.0, random_state=1).assign(
            **{TARGET: splits.train[TARGET].sample(frac=1.0, random_state=2).to_numpy()}
        ),
        splits.val,
        splits.test,
    )

    outcome = train.run(noisy, tracking, log=lambda _: None)

    assert (outcome.version, outcome.promoted) == ("2", False)
    assert train.export(tracking, splits, Path("bundle")).joinpath("metadata.json").is_file()
    assert bundle.load(Path("bundle")).metadata.version == "1"


def test_the_champion_is_compared_on_the_new_validation_split(
    splits: Splits, tracking: str
) -> None:
    train.run(splits, tracking, log=lambda _: None)
    # The score on the old data must not decide: with it, no new model could ever win.
    MlflowClient().set_model_version_tag(train.MODEL_NAME, "1", "val_pr_auc", "1.0")

    outcome = train.run(splits, tracking, log=lambda _: None)

    assert (outcome.version, outcome.promoted) == ("2", True)


def test_a_logged_model_pins_its_requirements(splits: Splits, tracking: str) -> None:
    outcome = train.run(splits, tracking, log=lambda _: None)

    model = mlflow.artifacts.download_artifacts(f"models:/{train.MODEL_NAME}/{outcome.version}")
    pinned = Path(model, "requirements.txt").read_text(encoding="utf-8").split()
    assert f"scikit-learn=={sklearn.__version__}" in pinned
    assert {line.split("==")[0] for line in pinned} >= set(train.REQUIREMENTS)


def test_bundle_keeps_threshold_and_test_metrics(served: bundle.Bundle) -> None:
    assert 0 < served.metadata.threshold < 1
    assert {"pr_auc", "recall", "precision"} <= set(served.metadata.test_metrics)


def test_bundle_keeps_the_counts_behind_the_test_metrics(served: bundle.Bundle) -> None:
    counts, metrics = served.metadata.test_counts, served.metadata.test_metrics
    hits = counts["true_positive"]

    assert sum(counts.values()) == len(split(readings(1500)).test)
    assert hits / (hits + counts["false_positive"]) == pytest.approx(metrics["precision"], abs=1e-4)
    assert hits / (hits + counts["false_negative"]) == pytest.approx(metrics["recall"], abs=1e-4)


def test_export_records_the_scikit_learn_that_fitted_the_model(
    splits: Splits, tracking: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    train.run(splits, tracking, log=lambda _: None)
    info = mlflow.models.get_model_info(f"models:/{train.MODEL_NAME}@{train.ALIAS}")
    info.flavors["sklearn"]["sklearn_version"] = "1.0.0"
    monkeypatch.setattr(mlflow.models, "get_model_info", lambda _: info)

    train.export(tracking, splits, Path("bundle"))

    recorded = json.loads(Path("bundle/metadata.json").read_text(encoding="utf-8"))["libraries"]
    assert recorded == bundle.installed_libraries() | {"scikit-learn": "1.0.0"}


def changed_bundle(source: Path, target: Path, change: dict[str, object]) -> Path:
    """A copy of a bundle with other metadata; None removes a field."""
    shutil.copytree(source, target)
    path = target / bundle.METADATA_FILE
    content = json.loads(path.read_text(encoding="utf-8")) | change
    path.write_text(json.dumps({k: v for k, v in content.items() if v is not None}), "utf-8")
    return target


def test_loading_with_the_recorded_libraries_is_quiet(
    bundle_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    loaded = bundle.load(bundle_dir)

    assert loaded.metadata.libraries["scikit-learn"] == sklearn.__version__
    assert not [r for r in caplog.records if r.name == "pmm.bundle"]


def test_loading_with_other_libraries_says_which(
    tmp_path: Path, bundle_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorded = bundle.installed_libraries() | {"scikit-learn": "1.0.0"}
    other = changed_bundle(bundle_dir, tmp_path / "bundle", {"libraries": recorded})

    bundle.load(other)

    (record,) = [r for r in caplog.records if r.name == "pmm.bundle"]
    assert record.levelno == logging.WARNING
    assert json.loads(record.getMessage()) == {
        "event": "library_mismatch",
        "differences": {"scikit-learn": {"bundle": "1.0.0", "installed": sklearn.__version__}},
    }


def test_a_bundle_of_an_older_version_says_what_to_do(tmp_path: Path, bundle_dir: Path) -> None:
    old = changed_bundle(bundle_dir, tmp_path / "bundle", {"test_counts": None, "libraries": None})

    with pytest.raises(bundle.BundleError, match=r"test_counts, libraries: .* `pmm export`"):
        bundle.load(old)
    with pytest.raises(SystemExit, match="`pmm export` again"):
        main(["serve", "--bundle", str(old)])


READING = {
    "type": "M",
    "air_temp_k": 300.0,
    "process_temp_k": 310.0,
    "rotational_speed_rpm": 1500.0,
    "torque_nm": 40.0,
    "tool_wear_min": 10.0,
}


def test_predict_flags_a_high_power_reading(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    risky = READING | {"torque_nm": 70.0, "rotational_speed_rpm": 1500.0}

    response = client.post("/predict", json={"readings": [READING, risky]})

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "1"
    assert [p["failure"] for p in body["predictions"]] == [False, True]


@pytest.mark.parametrize(
    "change",
    [{"type": "X"}, {"torque_nm": -1}, {"rotational_speed_rpm": "fast"}, {"extra": 1}],
)
def test_predict_rejects_invalid_readings(served: bundle.Bundle, change: dict[str, object]) -> None:
    response = TestClient(create_app(served)).post(
        "/predict", json={"readings": [READING | change]}
    )

    assert response.status_code == 422


@pytest.mark.parametrize("count", [0, 1001])
def test_predict_rejects_empty_and_oversized_batches(served: bundle.Bundle, count: int) -> None:
    response = TestClient(create_app(served)).post("/predict", json={"readings": [READING] * count})

    assert response.status_code == 422


def test_drift_needs_a_batch_and_reports_a_shift(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    shifted = readings(drift.MIN_BATCH, seed=5)
    shifted["air_temp_k"] += 8

    too_small = client.post("/drift", json={"readings": [READING] * (drift.MIN_BATCH - 1)})
    response = client.post(
        "/drift", json={"readings": shifted.drop(columns=[TARGET]).to_dict("records")}
    )

    assert too_small.status_code == 422
    assert response.json()["alert"] is True
    assert response.json()["features"][0]["feature"] == "air_temp_k"


def test_health_and_metadata(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/metadata").json()["name"] == train.MODEL_NAME


def test_api_key_protects_everything_except_the_probes(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served, api_key="s3cret"))
    body = {"readings": [READING]}

    assert client.post("/predict", json=body).status_code == 401
    assert client.post("/predict", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/metadata").status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.post("/drift", json=body).status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.post("/predict", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_without_an_api_key_the_api_is_open(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))

    assert client.post("/predict", json={"readings": [READING]}).status_code == 200


def test_ready_reports_a_model_that_cannot_predict(served: bundle.Bundle) -> None:
    class Broken:
        def predict_proba(self, _: object) -> None:
            raise RuntimeError("broken")

    broken = bundle.Bundle(Broken(), served.metadata)

    assert TestClient(create_app(broken)).get("/ready").status_code == 503


def test_oversized_bodies_get_413(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served, max_body_bytes=500))

    declared = client.post("/predict", json={"readings": [READING] * 10})
    chunked = client.post("/predict", content=iter([b'{"readings": [', b" " * 600, b"]}"]))
    small = client.post("/predict", json={"readings": [READING]})

    assert (declared.status_code, chunked.status_code, small.status_code) == (413, 413, 200)


def test_metrics_count_requests_and_predictions(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    risky = READING | {"torque_nm": 70.0}
    client.post("/predict", json={"readings": [READING, risky]})
    client.post("/predict", json={"readings": []})

    text = client.get("/metrics").text

    assert 'pmm_requests_total{method="POST",route="/predict",status="200"} 1.0' in text
    assert 'pmm_requests_total{method="POST",route="/predict",status="422"} 1.0' in text
    assert "pmm_readings_scored_total 2.0" in text
    assert "pmm_failures_predicted_total 1.0" in text
    assert 'pmm_model_info{name="ai4i-machine-failure"' in text


def test_metrics_of_two_apps_are_separate(served: bundle.Bundle) -> None:
    first, second = TestClient(create_app(served)), TestClient(create_app(served))
    first.post("/predict", json={"readings": [READING]})

    assert "pmm_readings_scored_total 0.0" in second.get("/metrics").text


def test_unknown_paths_share_one_metric_label(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    client.get("/nothing-here")
    client.get("/also-nothing")

    text = client.get("/metrics").text

    assert 'route="unmatched",status="404"} 2.0' in text
    assert "nothing-here" not in text


def test_unknown_methods_share_one_metric_label(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    client.request("INVENTED1", "/health")
    client.request("INVENTED2", "/health")
    client.delete("/health")

    text = client.get("/metrics").text

    assert 'pmm_requests_total{method="other",route="/health",status="405"} 2.0' in text
    assert 'pmm_requests_total{method="DELETE",route="/health",status="405"} 1.0' in text
    assert "INVENTED" not in text


def test_drift_sets_the_psi_gauge(served: bundle.Bundle) -> None:
    client = TestClient(create_app(served))
    batch = readings(drift.MIN_BATCH, seed=3).drop(columns=[TARGET]).to_dict("records")
    client.post("/drift", json={"readings": batch})

    assert 'pmm_drift_psi{feature="torque_nm"}' in client.get("/metrics").text


@pytest.mark.parametrize(
    ("sent", "echoed"),
    [("abc-123", True), ("", False), ("x" * 65, False), ("bad id;rm", False)],
)
def test_request_id_is_echoed_only_when_plain(
    served: bundle.Bundle, sent: str, echoed: bool
) -> None:
    response = TestClient(create_app(served)).get("/health", headers={"X-Request-ID": sent})

    returned = response.headers["X-Request-ID"]
    assert (returned == sent) is echoed
    assert returned


def test_each_request_is_logged_as_json_without_readings(
    served: bundle.Bundle, caplog: pytest.LogCaptureFixture
) -> None:
    client = TestClient(create_app(served))

    with caplog.at_level(logging.INFO, logger="pmm.api"):
        client.post("/predict", json={"readings": [READING]}, headers={"X-Request-ID": "r1"})

    entry = json.loads(caplog.records[-1].getMessage())
    assert entry | {"duration_ms": 0} == {
        "event": "request",
        "request_id": "r1",
        "method": "POST",
        "route": "/predict",
        "status": 200,
        "duration_ms": 0,
    }
    assert "torque" not in caplog.text


def test_a_crashing_request_is_counted_and_logged_as_500(
    served: bundle.Bundle, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken:
        def predict_proba(self, _: object) -> None:
            raise RuntimeError("broken")

    app = create_app(bundle.Bundle(Broken(), served.metadata))
    client = TestClient(app, raise_server_exceptions=False)

    with caplog.at_level(logging.INFO, logger="pmm.api"):
        response = client.post("/predict", json={"readings": [READING]})

    entry = json.loads(caplog.records[-1].getMessage())
    assert response.status_code == 500
    assert (entry["route"], entry["status"]) == ("/predict", 500)
    text = client.get("/metrics").text
    assert 'pmm_requests_total{method="POST",route="/predict",status="500"} 1.0' in text


def test_the_largest_drift_batch_fits_the_body_limit(served: bundle.Bundle) -> None:
    batch = readings(10_000, seed=3).drop(columns=[TARGET]).to_dict("records")

    response = TestClient(create_app(served)).post("/drift", json={"readings": batch})

    assert response.status_code == 200
