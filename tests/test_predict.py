import os
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

from src import predict, registry, train
from src.evaluate import fraud_scores
from src.load import load


@pytest.fixture
def root(train_cfg: dict, tmp_path: Path) -> str:
    train_cfg["paths"]["artifacts"] = str(tmp_path / "models")
    train_cfg["calibration"] = {"method": "platt", "end": 70}
    train.final(train_cfg)
    return train_cfg["paths"]["artifacts"]


@pytest.fixture
def txn(train_cfg: dict) -> dict:
    """The last row: large amounts are the made-up frauds, so this one is raised to be flagged."""
    row = load(train.data_path(train_cfg)).iloc[-1].to_dict()
    return {**row, "amount": 990.0}


def test_result_has_the_contract_keys(root: str, txn: dict) -> None:
    found = predict.predict(txn, root)
    assert set(found) == {"score", "decision", "reasons", "model_version", "latency_ms"}
    assert found["model_version"] == registry.current(root)
    assert 0 <= found["score"] <= 1 and found["latency_ms"] > 0


def test_score_matches_the_saved_model(root: str, txn: dict) -> None:
    model = registry.load(registry.current(root), root).model
    assert predict.predict(txn, root)["score"] == fraud_scores(model, pd.DataFrame([txn]))[0]


def test_after_the_fact_fields_change_nothing(root: str, txn: dict) -> None:
    changed = {**txn, "newbalanceOrig": 9e9, "isFraud": 1, "isFlaggedFraud": 1}
    assert predict.predict(changed, root)["score"] == predict.predict(txn, root)["score"]


def test_a_flagged_transaction_has_reasons_and_an_allowed_one_has_none(
    root: str, txn: dict
) -> None:
    run = predict.current_run(root)
    run.thresholds.update(block=0.0, review=0.0)
    flagged = predict.predict(txn, root)
    assert flagged["decision"] == "block"
    assert 1 <= len(flagged["reasons"]) <= 3
    run.thresholds.update(block=2.0, review=2.0)
    assert predict.predict(txn, root)["reasons"] == []


@pytest.mark.parametrize(
    ("score", "expected"), [(0.9, "block"), (0.5, "review"), (0.49, "allow"), (0.8, "block")]
)
def test_decide(score: float, expected: str) -> None:
    assert predict.decide(score, {"block": 0.8, "review": 0.5}) == expected


def test_a_missing_field_is_an_error(root: str, txn: dict) -> None:
    del txn["amount"]
    with pytest.raises(KeyError, match="amount"):
        predict.predict(txn, root)


def test_serving_does_not_import_training_tools() -> None:
    code = "import sys, src.predict; print({'mlflow', 'imblearn', 'matplotlib'} & set(sys.modules))"
    project = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=project, capture_output=True, text=True, check=False
    )
    assert done.stdout.strip() == "set()", done.stderr


def test_the_model_is_kept_in_memory_while_its_file_is_unchanged(root: str) -> None:
    assert predict.current_run(root) is predict.current_run(root)


def test_a_replaced_model_file_is_read_again(root: str, txn: dict, train_cfg: dict) -> None:
    """A running service must not keep scoring with the old model after an update."""
    before = predict.predict(txn, root)["score"]
    run_id = registry.current(root)
    rows = load(train.data_path(train_cfg)).iloc[:300]
    other = train.fit_model(train_cfg, rows.assign(isFraud=(rows["amount"] > 500).astype("int64")))
    old = registry.stamp(run_id, root)
    joblib.dump(other, Path(root) / run_id / "model.joblib")
    os.utime(Path(root) / run_id / "model.joblib", ns=(old[0] + 10**9, old[0] + 10**9))
    after = predict.predict(txn, root)["score"]
    assert after == fraud_scores(other, pd.DataFrame([txn]))[0]
    assert after != before


def test_switching_the_current_run_is_noticed(root: str, txn: dict) -> None:
    run = predict.current_run(root)
    registry.save("second", run.model, run.cfg, run.metrics, {"block": 2.0, "review": 2.0}, root)
    registry.set_current("second", root)
    found = predict.predict(txn, root)
    assert found["model_version"] == "second" and found["decision"] == "allow"
