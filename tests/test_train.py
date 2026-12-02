from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from src import evaluate, train
from src.load import read_config


@pytest.fixture
def train_cfg(tmp_path: Path) -> dict:
    rng = np.random.default_rng(0)
    n = 600
    amount = rng.uniform(10, 1000, n)
    data = pd.DataFrame(
        {
            "step": np.sort(rng.integers(1, 101, n)),
            "type": rng.choice(["TRANSFER", "CASH_OUT"], n),
            "amount": amount,
            "nameOrig": [f"C{i}" for i in range(n)],
            "oldbalanceOrg": rng.uniform(0, 2000, n),
            "newbalanceOrig": 0.0,
            "nameDest": [f"C9{i}" for i in rng.integers(0, 30, n)],
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
            "isFraud": (amount > 900).astype("int64"),
            "isFlaggedFraud": 0,
        }
    ).astype({"type": "str", "isFlaggedFraud": "int64", "step": "int64"})
    path = tmp_path / "data.parquet"
    data.to_parquet(path, index=False)

    cfg = read_config()
    cfg["paths"]["sample"] = str(path)
    cfg["split"] = {"train_end": 60, "val_end": 80, "test_end": 90}
    cfg["training"] = {"data": "sample", "model": "lightgbm", "imbalance": "class_weight"}
    cfg["models"]["lightgbm"].update(n_estimators=20, min_child_samples=5, n_jobs=1)
    cfg["models"]["random_forest"].update(n_estimators=10, n_jobs=1)
    cfg["imbalance"] = {"undersample_ratio": 0.5, "smote_ratio": 0.5, "smote_neighbors": 3}
    cfg["evaluation"]["bootstrap_rounds"] = 10
    cfg["mlflow"] = {
        "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        "artifact_dir": str(tmp_path / "artifacts"),
        "experiment": "test",
    }
    return cfg


def test_run_logs_metrics_params_and_files(train_cfg: dict) -> None:
    logged = mlflow.get_run(train.run(train_cfg))
    assert logged.data.metrics["pr_auc"] > 0.5
    assert logged.data.params["model"] == "lightgbm"
    assert len(logged.data.params["data_sha256"]) == 64
    files = {f.path for f in mlflow.MlflowClient().list_artifacts(logged.info.run_id)}
    assert files == {"config.yaml", "precision_recall.png"}


@pytest.mark.parametrize("model", ["rule", "logistic_regression", "random_forest", "lightgbm"])
def test_every_model_runs(train_cfg: dict, model: str) -> None:
    train_cfg["training"]["model"] = model
    assert train.run(train_cfg)


@pytest.mark.parametrize("method", ["none", "undersample", "smotenc"])
def test_every_imbalance_method_runs(train_cfg: dict, method: str) -> None:
    train_cfg["training"]["imbalance"] = method
    assert train.run(train_cfg)


def test_same_config_gives_same_score(train_cfg: dict) -> None:
    scores = [mlflow.get_run(train.run(train_cfg)).data.metrics["pr_auc"] for _ in range(2)]
    assert scores[0] == scores[1]


def test_only_training_is_fitted_and_only_validation_is_scored(
    train_cfg: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitted, scored = [], []
    real_fit, real_score = train.fit_model, evaluate.fraud_scores

    def spy_fit(cfg: dict, rows: pd.DataFrame) -> object:
        fitted.append(rows)
        return real_fit(cfg, rows)

    def spy_score(model: object, rows: pd.DataFrame) -> np.ndarray:
        scored.append(rows)
        return real_score(model, rows)

    monkeypatch.setattr(train, "fit_model", spy_fit)
    monkeypatch.setattr(evaluate, "fraud_scores", spy_score)
    train.run(train_cfg)
    assert len(fitted) == len(scored) == 1
    assert fitted[0]["step"].max() <= 60
    assert scored[0]["step"].min() > 60 and scored[0]["step"].max() <= 80


def test_compare_runs_every_experiment(train_cfg: dict) -> None:
    table = train.compare(train_cfg)
    assert len(table) == 4 + 3 + 2
    assert table["pr_auc"].is_monotonic_decreasing
