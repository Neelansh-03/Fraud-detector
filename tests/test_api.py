import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src import api, predict, registry, train

GOOD = {
    "step": 90,
    "type": "TRANSFER",
    "amount": 990.0,
    "nameOrig": "C1",
    "oldbalanceOrg": 1000.0,
    "nameDest": "C93",
}


@pytest.fixture
def client(train_cfg: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    root = str(tmp_path / "models")
    train_cfg["paths"]["artifacts"] = root
    train_cfg["calibration"] = {"method": "platt", "end": 70}
    train.final(train_cfg)
    monkeypatch.setattr(api, "MODEL_ROOT", root)
    monkeypatch.setitem(api.SETTINGS, "log_path", str(tmp_path / "logs" / "p.jsonl"))
    monkeypatch.setitem(api.SETTINGS, "history_path", str(tmp_path / "logs" / "history.jsonl"))
    with TestClient(api.app) as client:
        yield client


def log_lines() -> list[dict[str, Any]]:
    path = Path(api.SETTINGS["log_path"])
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_score_matches_predict(client: TestClient) -> None:
    answer = client.post("/score", json=GOOD)
    assert answer.status_code == 200
    expected = predict.predict(GOOD, api.MODEL_ROOT)
    for name in ("score", "decision", "model_version"):
        assert answer.json()[name] == expected[name]
    assert answer.json()["reasons"] == [list(reason) for reason in expected["reasons"]]


def test_batch_gives_the_same_scores_as_single_calls(client: TestClient) -> None:
    txns = [GOOD, {**GOOD, "amount": 20.0}]
    answers = client.post("/score/batch", json=txns).json()
    singles = [client.post("/score", json=txn).json() for txn in txns]
    assert [a["score"] for a in answers] == [s["score"] for s in singles]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step", 0),
        ("step", 10**30),
        ("step", 1.5),
        ("type", "UPI"),
        ("amount", -1.0),
        ("amount", "100"),
        ("amount", None),
        ("nameOrig", "bob"),
        ("nameDest", "C" + "1" * 100),
        ("oldbalanceOrg", -0.01),
        ("newbalanceOrig", 0.0),
        ("isFraud", 0),
    ],
)
def test_bad_input_names_the_field(client: TestClient, field: str, value: object) -> None:
    answer = client.post("/score", json={**GOOD, field: value})
    assert answer.status_code == 422
    assert [e["field"] for e in answer.json()["errors"]] == [field]
    assert answer.json()["errors"][0]["problem"]
    assert log_lines() == []


@pytest.mark.parametrize("field", list(GOOD))
def test_missing_field_is_named(client: TestClient, field: str) -> None:
    answer = client.post("/score", json={k: v for k, v in GOOD.items() if k != field})
    assert answer.status_code == 422
    assert answer.json()["errors"][0]["field"] == field


@pytest.mark.parametrize("body", ['{"amount": NaN}', "not json", "[]"])
def test_broken_bodies_are_rejected_cleanly(client: TestClient, body: str) -> None:
    answer = client.post("/score", content=body, headers={"Content-Type": "application/json"})
    assert answer.status_code == 422
    assert answer.json()["errors"]


def test_infinite_amount_is_rejected(client: TestClient) -> None:
    body = json.dumps(GOOD).replace("990.0", "Infinity")
    answer = client.post("/score", content=body, headers={"Content-Type": "application/json"})
    assert answer.status_code == 422


@pytest.mark.parametrize("size", [0, api.SETTINGS["max_batch"] + 1])
def test_batch_size_limits(client: TestClient, size: int) -> None:
    assert client.post("/score/batch", json=[GOOD] * size).status_code == 422


def test_batch_error_names_the_row(client: TestClient) -> None:
    answer = client.post("/score/batch", json=[GOOD, {**GOOD, "amount": -1.0}])
    assert answer.json()["errors"][0]["field"] == "1.amount"
    assert log_lines() == []


def test_each_scored_transaction_is_logged(client: TestClient) -> None:
    client.post("/score", json=GOOD)
    client.post("/score/batch", json=[GOOD, GOOD])
    lines = log_lines()
    assert len(lines) == 3
    assert set(lines[0]) == {
        "time",
        "request_id",
        "inputs",
        "score",
        "decision",
        "latency_ms",
        "model_version",
    }
    assert lines[0]["inputs"] == GOOD


def test_health_and_model_info(client: TestClient) -> None:
    version = registry.current(api.MODEL_ROOT)
    assert client.get("/health").json() == {"status": "ok", "model_version": version}
    info = client.get("/model-info").json()
    assert info["model_version"] == version
    assert {"block", "review"} <= set(info["thresholds"])
    assert "pr_auc" in info["metrics"]


def stderr_events(capsys: pytest.CaptureFixture[str], event: str) -> list[dict[str, Any]]:
    found = [
        json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")
    ]
    return [line for line in found if line["event"] == event]


def test_every_response_has_a_request_id(client: TestClient) -> None:
    made = client.get("/health").headers["X-Request-ID"]
    assert len(made) == 32
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == (
        "abc-123"
    )
    unsafe = client.get("/health", headers={"X-Request-ID": "bad id; drop table"})
    assert len(unsafe.headers["X-Request-ID"]) == 32


def test_each_request_is_logged_as_json(
    client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    client.post("/score", json={**GOOD, "amount": -1.0}, headers={"X-Request-ID": "r-1"})
    (line,) = stderr_events(capsys, "request")
    assert line["request_id"] == "r-1" and line["path"] == "/score"
    assert line["status"] == 422 and line["method"] == "POST" and line["latency_ms"] >= 0


def test_the_prediction_log_shares_the_request_id(client: TestClient) -> None:
    given = client.post("/score/batch", json=[GOOD, GOOD]).headers["X-Request-ID"]
    assert [line["request_id"] for line in log_lines()] == [given, given]


def test_a_crash_gives_a_short_json_error_and_a_logged_traceback(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(txn: dict, root: str | None) -> dict:
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(api, "predict", broken)
    capsys.readouterr()
    answer = client.post("/score", json=GOOD, headers={"X-Request-ID": "crash-1"})
    assert answer.status_code == 500
    assert answer.json() == {
        "errors": [{"field": "server", "problem": "internal error"}],
        "request_id": "crash-1",
    }
    assert "secret" not in answer.text
    (failed,) = stderr_events(capsys, "request_failed")
    assert "RuntimeError: secret internal detail" in failed["error"]
    assert log_lines() == []


def test_the_model_folder_can_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(api.MODEL_ROOT_VARIABLE, raising=False)
    assert api.model_root() == api.SETTINGS["model_root"]
    monkeypatch.setenv(api.MODEL_ROOT_VARIABLE, "app/demo")
    assert api.model_root() == "app/demo"


def test_history_adds_settled_payments_once(client: TestClient) -> None:
    payment = {**GOOD, "step": 85, "nameOrig": "C55501"}
    assert client.post("/history", json=[payment]).json() == {"added": 1}
    assert client.post("/history", json=[payment]).json() == {"added": 0}
    builder = predict.builder_of(predict.current_run(api.MODEL_ROOT).model)
    assert "C55501" in {sender for _, sender in builder.added_[GOOD["nameDest"]]}


def test_history_checks_every_row(client: TestClient) -> None:
    answer = client.post("/history", json=[GOOD, {**GOOD, "amount": -1.0}])
    assert answer.status_code == 422
    assert answer.json()["errors"][0]["field"] == "1.amount"


def test_scoring_through_the_api_adds_no_history(client: TestClient) -> None:
    client.post("/score", json=GOOD)
    builder = predict.builder_of(predict.current_run(api.MODEL_ROOT).model)
    assert not getattr(builder, "added_", {})


def test_the_api_keeps_settled_payments_in_its_file(client: TestClient) -> None:
    client.post("/history", json=[{**GOOD, "step": 86, "nameOrig": "C55502"}])
    lines = Path(api.SETTINGS["history_path"]).read_text().splitlines()
    assert json.loads(lines[-1])["nameOrig"] == "C55502"


def test_history_can_be_switched_off_for_a_public_server(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(api.HISTORY_VARIABLE, "")
    answer = client.post("/history", json=[GOOD])
    assert answer.status_code == 403
    assert api.history_path() is None
    assert client.post("/score", json=GOOD).status_code == 200


def test_the_history_file_can_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(api.HISTORY_VARIABLE, raising=False)
    assert api.history_path() == api.SETTINGS["history_path"] and api.history_enabled()
    monkeypatch.setenv(api.HISTORY_VARIABLE, "elsewhere/h.jsonl")
    assert api.history_path() == "elsewhere/h.jsonl" and api.history_enabled()
