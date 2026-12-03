from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import predict
from src.load import read_config
from src.schema import COLUMN_TYPES


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Made-up rows: 40 payees, payee i receives (i % 3) + 1 payments."""
    rows = []
    for payee in range(40):
        for _ in range(payee % 3 + 1):
            n = len(rows)
            rows.append(
                [n + 1, "TRANSFER", 10.5, f"C{n}", 100.0, 89.5, f"C9{payee}", 0.0, 10.5, n % 2, 0]
            )
    return pd.DataFrame(rows, columns=list(COLUMN_TYPES)).astype(COLUMN_TYPES)


@pytest.fixture
def cfg(tmp_path: Path) -> dict:
    return {
        "paths": {
            "raw_csv": str(tmp_path / "raw.csv"),
            "parquet": str(tmp_path / "processed" / "data.parquet"),
            "sample": str(tmp_path / "sample" / "data.parquet"),
        },
        "parquet": {"compression": "zstd"},
        "sample": {"payee_fraction": 0.25},
        "seed": 42,
    }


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


@pytest.fixture(autouse=True)
def no_history_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """The API's start-up sets predict.HISTORY_PATH; put it back after every test."""
    monkeypatch.setattr(predict, "HISTORY_PATH", None)
