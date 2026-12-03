import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml

from src import evaluate, predict, registry, train
from src.load import load
from src.split import time_split


def test_run_logs_metrics_params_and_files(train_cfg: dict) -> None:
    logged = mlflow.get_run(train.run(train_cfg))
    assert logged.data.metrics["pr_auc"] >= train_cfg["quality"]["min_fixture_pr_auc"]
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
    assert len(table) == 4 + 3 + 3
    assert table["pr_auc"].is_monotonic_decreasing


def test_platt_keeps_the_ranking_and_fixes_inflated_scores(train_cfg: dict) -> None:
    rows, val, _ = time_split(load(train.data_path(train_cfg)), train_cfg)
    base = train.fit_model(train_cfg, rows)
    before = evaluate.fraud_scores(base, val)
    after = evaluate.fraud_scores(train.PlattCalibrated(base).fit(val, val["isFraud"]), val)
    assert (np.diff(after[np.argsort(before, kind="stable")]) >= 0).all()
    assert after.mean() == pytest.approx(val["isFraud"].mean(), abs=0.05)


def test_final_saves_a_current_model_with_thresholds(train_cfg: dict, tmp_path: Path) -> None:
    train_cfg["paths"]["artifacts"] = str(tmp_path / "models")
    train_cfg["calibration"] = {"method": "platt", "end": 70}
    run_id = train.final(train_cfg)
    root = train_cfg["paths"]["artifacts"]
    assert registry.current(root) == run_id
    saved = registry.load(run_id, root)
    assert saved.thresholds["block"] >= saved.thresholds["review"]
    assert saved.metrics["cost"] <= saved.metrics["cost_allow_all"]
    assert isinstance(saved.model, train.PlattCalibrated)


def test_model_saved_by_the_command_line_loads_here(train_cfg: dict, tmp_path: Path) -> None:
    train_cfg["paths"]["artifacts"] = str(tmp_path / "models")
    train_cfg["calibration"] = {"method": "platt", "end": 70}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
    project = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-m", "src.train", "--final"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(project)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    root = train_cfg["paths"]["artifacts"]
    saved = registry.load(registry.current(root), root)
    assert type(saved.model).__module__ == "src.predict"


def test_demo_bundle_scores_its_examples_like_the_full_model(
    train_cfg: dict, tmp_path: Path
) -> None:
    train_cfg["paths"]["artifacts"] = str(tmp_path / "models")
    train_cfg["calibration"] = {"method": "platt", "end": 70}
    train_cfg["demo"].update(root=str(tmp_path / "demo"), cutoffs=5, curve_points=20)
    run_id = train.final(train_cfg)
    folder = train.export_demo(train_cfg)
    examples = json.loads((folder / "examples.json").read_text())
    assert examples
    for example in examples:
        found = predict.predict(example["txn"], train_cfg["demo"]["root"])
        assert found["score"] == pytest.approx(example["score"], abs=1e-12)
        assert found["decision"] == example["decision"]
        assert found["model_version"] == run_id
        assert 70 < example["txn"]["step"] <= 80  # validation, never test or live

    table = pd.read_csv(folder / "cutoffs.csv")
    saved = registry.load(run_id, train_cfg["demo"]["root"])
    row = table[
        (table["block"] == saved.thresholds["block"])
        & (table["review"] == saved.thresholds["review"])
    ]
    assert row["cost"].item() == saved.metrics["cost"]
    assert (table["block"] >= table["review"]).all()
    curve = pd.read_csv(folder / "pr_curve.csv")
    assert curve["recall"].between(0, 1).all() and len(curve) <= 20

    pool = pd.read_parquet(folder / train_cfg["demo"]["pool_file"])
    assert pool["step"].between(71, 80).all()  # threshold rows only, never test or live
    for txn in pool.sample(min(len(pool), 50), random_state=0).to_dict("records"):
        assert predict.predict(txn, train_cfg["demo"]["root"])["score"] == txn["score"]


def test_demo_export_can_keep_only_example_payees(train_cfg: dict, tmp_path: Path) -> None:
    train_cfg["paths"]["artifacts"] = str(tmp_path / "models")
    train_cfg["calibration"] = {"method": "platt", "end": 70}
    train_cfg["demo"].update(root=str(tmp_path / "demo"), history="examples", cutoffs=5)
    train.final(train_cfg)
    folder = train.export_demo(train_cfg)
    assert not (folder / train_cfg["demo"]["pool_file"]).exists()
    train_cfg["demo"]["history"] = "typo"
    with pytest.raises(ValueError, match="Unknown demo history"):
        train.export_demo(train_cfg)


def test_exporting_again_replaces_the_bundle(train_cfg: dict, tmp_path: Path) -> None:
    train_cfg["paths"]["artifacts"] = str(tmp_path / "models")
    train_cfg["calibration"] = {"method": "platt", "end": 70}
    train_cfg["demo"].update(root=str(tmp_path / "demo"), cutoffs=5)
    train.final(train_cfg)
    assert train.export_demo(train_cfg) == train.export_demo(train_cfg)


def test_test_set_is_scored_once_on_test_steps_only(train_cfg: dict, tmp_path: Path) -> None:
    train_cfg["paths"]["artifacts"] = str(tmp_path / "models")
    train_cfg["calibration"] = {"method": "platt", "end": 70}
    train_cfg["final_test"]["latency_rows"] = 5
    run_id = train.final(train_cfg)
    found = train.final_test(train_cfg)
    assert found["first_step"] >= 81 and found["last_step"] <= 90
    data = load(train_cfg["paths"]["sample"])
    assert found["rows"] == data["step"].between(81, 90).sum()
    assert 0 <= found["pr_auc_low"] <= found["pr_auc"] <= found["pr_auc_high"] <= 1
    assert {"cost", "rule_cost", "flag_recall", "latency_ms_p95"} <= set(found)
    saved = tmp_path / "models" / run_id / train_cfg["final_test"]["file"]
    assert json.loads(saved.read_text())["rows"] == found["rows"]
    with pytest.raises(FileExistsError, match="already scored once"):
        train.final_test(train_cfg)
