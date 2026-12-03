"""Random search for LightGBM settings on time folds inside the training period."""

from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import train
from src.load import load, read_config
from src.split import time_split


def folds(df: pd.DataFrame, cfg: dict[str, Any]) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Fit on the past, check on the next steps. Never reaches past the training period."""
    settings = cfg["tuning"]
    if max(settings["fold_ends"]) + settings["fold_length"] > cfg["split"]["train_end"]:
        raise ValueError("A tuning fold reaches past the training period")
    pairs = []
    for end in settings["fold_ends"]:
        later = end + settings["fold_length"]
        pairs.append((df[df["step"] <= end], df[(df["step"] > end) & (df["step"] <= later)]))
    return pairs


def trial_settings(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """The current settings first, then random combinations from the search space."""
    rng = np.random.default_rng(cfg["seed"])
    trials = [dict(cfg["models"]["lightgbm"])]
    for _ in range(cfg["tuning"]["trials"] - 1):
        drawn = {name: rng.choice(values).item() for name, values in cfg["tuning"]["space"].items()}
        trials.append({**cfg["models"]["lightgbm"], **drawn})
    return trials


def prepare_folds(cfg: dict[str, Any]) -> list[tuple]:
    """Build the features once per fold: fit inputs, weights, check inputs and labels."""
    df = load(train.data_path(cfg))
    training, _, _ = time_split(df, cfg)
    prepared = []
    for fit_rows, check_rows in folds(training, cfg):
        features, scaler, X, y, weights = train.prepare(cfg, fit_rows)
        X_check = scaler.transform(features.transform(check_rows))
        prepared.append((X, y, weights, X_check, check_rows["isFraud"]))
    return prepared


def score_trial(params: dict[str, Any], prepared: list[tuple], seed: int) -> list[float]:
    scores = []
    for X, y, weights, X_check, y_check in prepared:
        model = train.MODELS["lightgbm"](**params, random_state=seed)
        model.fit(X, y, sample_weight=weights)
        scores.append(float(average_precision_score(y_check, model.predict_proba(X_check)[:, 1])))
    return scores


def search(cfg: dict[str, Any]) -> pd.DataFrame:
    """Score every trial, log it to MLflow, and return the table, best first."""
    prepared = prepare_folds(cfg)
    train.start_mlflow(cfg)
    rows = []
    for number, params in enumerate(trial_settings(cfg), start=1):
        scores = score_trial(params, prepared, cfg["seed"])
        row = {
            "trial": number,
            "mean_pr_auc": float(np.mean(scores)),
            "fold_scores": scores,
            **params,
        }
        with mlflow.start_run(run_name=f"tune-{number}"):
            mlflow.log_params({**params, "data": cfg["training"]["data"], "stage": "tuning"})
            mlflow.log_metric("mean_pr_auc", row["mean_pr_auc"])
            for fold, score in enumerate(scores, start=1):
                mlflow.log_metric(f"fold_{fold}_pr_auc", score)
        print(number, round(row["mean_pr_auc"], 4), [round(s, 4) for s in scores], flush=True)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_pr_auc", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    print(search(read_config()).to_string())
