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
    predict.current_run.cache_clear()
    monkeypatch.setattr(api, "MODEL_ROOT", root)
    monkeypatch.setitem(api.SETTINGS, "log_path", str(tmp_path / "logs" / "p.jsonl"))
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
    assert set(lines[0]) == {"time", "inputs", "score", "decision", "latency_ms", "model_version"}
    assert lines[0]["inputs"] == GOOD


def test_health_and_model_info(client: TestClient) -> None:
    version = registry.current(api.MODEL_ROOT)
    assert client.get("/health").json() == {"status": "ok", "model_version": version}
    info = client.get("/model-info").json()
    assert info["model_version"] == version
    assert {"block", "review"} <= set(info["thresholds"])
    assert "pr_auc" in info["metrics"]
