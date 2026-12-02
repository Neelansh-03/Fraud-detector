"""Fit one experiment from config and log it to MLflow. Never touches the test set."""

import copy
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import evaluate, imbalance
from src.features import build_pipeline
from src.load import load, read_config
from src.split import time_split

MODELS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "lightgbm": LGBMClassifier,
}
RULE = "rule"


@lru_cache(maxsize=1)
def _load_once(path: str) -> pd.DataFrame:
    return load(path)


def data_path(cfg: dict[str, Any]) -> str:
    names = {"sample": "sample", "full": "parquet"}
    return cfg["paths"][names[cfg["training"]["data"]]]


def fit_model(cfg: dict[str, Any], train: pd.DataFrame) -> Any:
    """Fit features, scaling and model on training rows; return one model for raw rows."""
    name = cfg["training"]["model"]
    if name == RULE:
        return evaluate.RuleBaseline()
    features = build_pipeline(cfg)
    scaler = StandardScaler().set_output(transform="pandas")
    X = scaler.fit_transform(features.fit_transform(train))
    X, y, weights = imbalance.apply(X, train["isFraud"], cfg["training"]["imbalance"], cfg)
    model = MODELS[name](**cfg["models"][name], random_state=cfg["seed"])
    model.fit(X, y, sample_weight=weights)
    return Pipeline([("features", features), ("scale", scaler), ("model", model)])


def _start_mlflow(cfg: dict[str, Any]) -> None:
    settings = cfg["mlflow"]
    Path(settings["artifact_dir"]).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(settings["tracking_uri"])
    if mlflow.get_experiment_by_name(settings["experiment"]) is None:
        location = Path(settings["artifact_dir"]).resolve().as_uri()
        mlflow.create_experiment(settings["experiment"], artifact_location=location)
    mlflow.set_experiment(settings["experiment"])


def run(cfg: dict[str, Any]) -> str:
    """Train and validate the experiment named in the config; return its MLflow run id."""
    path = data_path(cfg)
    train, val, _ = time_split(_load_once(path), cfg)
    model = fit_model(cfg, train)
    scores = evaluate.fraud_scores(model, val)
    results = evaluate.metrics(val["isFraud"], scores, val["type"])
    results["pr_auc_low"], results["pr_auc_high"] = evaluate.bootstrap_range(
        val["isFraud"], scores, cfg["evaluation"]["bootstrap_rounds"], cfg["seed"]
    )

    training, features = cfg["training"], cfg["features"]
    _start_mlflow(cfg)
    with mlflow.start_run(run_name=f"{training['model']}-{training['imbalance']}") as active:
        mlflow.log_params(
            {
                **training,
                "feature_set": features["set"],
                "share_cap": features["share_cap"],
                "seed": cfg["seed"],
                "train_rows": len(train),
                "val_rows": len(val),
                "data_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                **cfg["models"].get(training["model"], {}),
            }
        )
        mlflow.log_metrics(results)
        mlflow.log_dict(cfg, "config.yaml")
        mlflow.log_figure(
            evaluate.pr_figure(val["isFraud"], scores, "Precision-recall, validation"),
            "precision_recall.png",
        )
        return active.info.run_id


def _variant(cfg: dict[str, Any], section: str, **changes: Any) -> dict[str, Any]:
    changed = copy.deepcopy(cfg)
    changed[section].update(changes)
    return changed


def compare(cfg: dict[str, Any]) -> pd.DataFrame:
    """Run every experiment in the config and return the comparison table."""
    rows: list[dict[str, Any]] = []

    def record(experiment: dict[str, Any], note: str) -> dict[str, Any]:
        run_id = run(experiment)
        logged = mlflow.get_run(run_id).data.metrics
        training = experiment["training"]
        row = {
            "model": training["model"],
            "imbalance": "-" if training["model"] == RULE else training["imbalance"],
            "note": note,
            "pr_auc": logged["pr_auc"],
            "low": logged["pr_auc_low"],
            "high": logged["pr_auc_high"],
            "recall_at_90_precision": logged["recall_at_90_precision"],
            "run_id": run_id,
        }
        rows.append(row)
        print(row, flush=True)
        return row

    settings = cfg["comparison"]
    weighted = [
        record(_variant(cfg, "training", model=name, imbalance="class_weight"), "main set")
        for name in settings["models"]
    ]
    learned = [row for row in weighted if row["model"] != RULE]
    best = max(learned, key=lambda row: row["pr_auc"])["model"]
    for method in settings["imbalance"]:
        record(_variant(cfg, "training", model=best, imbalance=method), "main set")
    best_cfg = _variant(cfg, "training", model=best, imbalance="class_weight")
    record(_variant(best_cfg, "features", share_cap=None), "report only: share uncapped")
    record(_variant(best_cfg, "features", set="with_balance_errors"), "report only: balance errors")
    return evaluate.comparison_table(rows)


if __name__ == "__main__":
    print(compare(read_config()).to_string())
