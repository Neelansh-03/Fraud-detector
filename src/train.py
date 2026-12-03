"""Fit one experiment from config and log it to MLflow. Never touches the test set."""

import argparse
import copy
import hashlib
import json
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import evaluate, explain, imbalance, registry, threshold
from src.features import build_pipeline
from src.load import load, read_config
from src.log import get_logger
from src.predict import INPUT_FIELDS, PlattCalibrated, decide, predict
from src.split import time_split

MODELS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "lightgbm": LGBMClassifier,
}
RULE = "rule"
logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _load_once(path: str) -> pd.DataFrame:
    return load(path)


def data_path(cfg: dict[str, Any]) -> str:
    names = {"sample": "sample", "full": "parquet"}
    return cfg["paths"][names[cfg["training"]["data"]]]


def prepare(cfg: dict[str, Any], train: pd.DataFrame) -> tuple:
    """Fit features and scaling on training rows; return them with the model inputs."""
    features = build_pipeline(cfg)
    scaler = StandardScaler().set_output(transform="pandas")
    X = scaler.fit_transform(features.fit_transform(train))
    X, y, weights = imbalance.apply(X, train["isFraud"], cfg["training"]["imbalance"], cfg)
    return features, scaler, X, y, weights


def fit_model(cfg: dict[str, Any], train: pd.DataFrame) -> Any:
    """Fit features, scaling and model on training rows; return one model for raw rows."""
    name = cfg["training"]["model"]
    if name == RULE:
        return evaluate.RuleBaseline()
    features, scaler, X, y, weights = prepare(cfg, train)
    model = MODELS[name](**cfg["models"][name], random_state=cfg["seed"])
    model.fit(X, y, sample_weight=weights)
    return Pipeline([("features", features), ("scale", scaler), ("model", model)])


def start_mlflow(cfg: dict[str, Any]) -> None:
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
    start_mlflow(cfg)
    with mlflow.start_run(run_name=f"{training['model']}-{training['imbalance']}") as active:
        mlflow.log_params(
            {
                **training,
                "feature_set": features["set"],
                "share_cap": features["share_cap"],
                "use_hour": features["use_hour"],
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
        logger.info(
            "run_finished",
            run_id=active.info.run_id,
            model=training["model"],
            imbalance=training["imbalance"],
            pr_auc=results["pr_auc"],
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
    record(_variant(best_cfg, "features", use_hour=True), "report only: with hour")
    return evaluate.comparison_table(rows)


@dataclass
class Fitted:
    """A fitted model, the rows that picked its thresholds, and their scores."""

    base: Any
    model: Any
    chosen: pd.DataFrame
    raw: np.ndarray
    scores: np.ndarray
    thresholds: dict[str, float]
    unlimited: dict[str, float]


def fit_and_pick(
    cfg: dict[str, Any], train: pd.DataFrame, val: pd.DataFrame, calibration_end: int
) -> Fitted:
    """Fit on train; calibrate on val up to calibration_end; pick thresholds on the rest of val.

    val must be one continuous period straight after the data the payee history ends with.
    """
    base = fit_model(cfg, train)
    late = (val["step"] > calibration_end).to_numpy()
    model = base
    if cfg["calibration"]["method"] == "platt":
        model = PlattCalibrated(base).fit(val[~late], val.loc[~late, "isFraud"])

    # Score the whole validation period, so payee history has no gap, then keep the late part.
    raw, scores = evaluate.fraud_scores(base, val)[late], evaluate.fraud_scores(model, val)[late]
    chosen = val[late]
    y, amounts = chosen["isFraud"].to_numpy(), chosen["amount"].to_numpy()
    unlimited_costs = {**cfg["costs"], "max_block_share": 1.0, "max_review_share": 1.0}
    return Fitted(
        base=base,
        model=model,
        chosen=chosen,
        raw=raw,
        scores=scores,
        thresholds=threshold.pick(y, scores, amounts, cfg["costs"]),
        unlimited=threshold.pick(y, scores, amounts, unlimited_costs),
    )


def final(cfg: dict[str, Any]) -> str:
    """Fit, calibrate, choose thresholds, save and set the current run. Test rows stay unused."""
    train, val, _ = time_split(_load_once(data_path(cfg)), cfg)
    fitted = fit_and_pick(cfg, train, val, cfg["calibration"]["end"])
    base, model, chosen, raw, scores = (
        fitted.base,
        fitted.model,
        fitted.chosen,
        fitted.raw,
        fitted.scores,
    )
    thresholds, unlimited = fitted.thresholds, fitted.unlimited
    y, amounts, types = chosen["isFraud"], chosen["amount"], chosen["type"]

    def decisions(picked: dict[str, float], prefix: str) -> dict[str, float]:
        found = evaluate.decision_metrics(y, scores, amounts, types, picked, cfg["costs"])
        return {prefix + name: value for name, value in found.items()}

    rule = evaluate.fraud_scores(evaluate.RuleBaseline(), chosen)
    rule_found = evaluate.decision_metrics(
        y, rule, amounts, types, {"block": 0.5, "review": 0.5}, cfg["costs"]
    )
    metrics = {
        **evaluate.metrics(y, scores, types),
        **decisions(thresholds, ""),
        **decisions(unlimited, "unlimited_"),
        **{f"rule_{name}": value for name, value in rule_found.items()},
        **{f"raw_{name}": v for name, v in evaluate.calibration_metrics(y, raw).items()},
        **evaluate.calibration_metrics(y, scores),
    }
    importance = explain.global_importance(
        base, val, cfg["explain"]["merge"], cfg["explain"]["global_rows"], cfg["seed"]
    )

    start_mlflow(cfg)
    with mlflow.start_run(run_name="final") as active:
        run_id = active.info.run_id
        mlflow.log_params({**cfg["training"], **cfg["models"]["lightgbm"], "stage": "final"})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(cfg, "config.yaml")
        mlflow.log_dict(importance.to_dict(), "shap_importance.json")
        mlflow.log_figure(
            evaluate.calibration_figure(y, {"raw": raw, "calibrated": scores}, 10),
            "calibration.png",
        )
        mlflow.log_figure(
            evaluate.pr_figure(y, scores, "Precision-recall, threshold part"), "pr.png"
        )
        saved = {
            **thresholds,
            "unlimited_block": unlimited["block"],
            "unlimited_review": unlimited["review"],
        }
        registry.save(run_id, model, cfg, metrics, saved, cfg["paths"]["artifacts"])
        registry.set_current(run_id, cfg["paths"]["artifacts"])
    logger.info("final_saved", run_id=run_id, pr_auc=metrics["pr_auc"], cost=metrics["cost"])
    print("Global importance (mean absolute SHAP):")
    print(importance.round(4).to_string())
    return run_id


def export_demo(cfg: dict[str, Any]) -> Path:
    """Write the bundle the app uses: the same model with less payee history.

    demo.history "examples" keeps the example payees only; "threshold_rows" keeps every payee in
    the validation steps that picked the thresholds, and writes those rows for random draws.
    Test rows stay unused.
    """
    settings, artifacts = cfg["demo"], cfg["paths"]["artifacts"]
    if settings["history"] not in ("examples", "threshold_rows"):
        raise ValueError(f"Unknown demo history: {settings['history']}")
    run = registry.load(registry.current(artifacts), artifacts)
    if run.cfg.get("windows"):
        # A retrained run tuned on other steps; the split below would give it rows it learned from.
        raise ValueError(f"Run {run.run_id} was retrained; the demo export supports final runs")
    train, val, _ = time_split(_load_once(data_path(run.cfg)), run.cfg)
    late = (val["step"] > run.cfg["calibration"]["end"]).to_numpy()
    scores, chosen = evaluate.fraud_scores(run.model, val)[late], val[late]
    decisions = [decide(score, run.thresholds) for score in scores]

    groups = chosen.assign(score=scores, decision=decisions).groupby(["isFraud", "decision"])
    examples = pd.concat(
        [
            group.sample(min(len(group), settings["examples_per_group"]), random_state=cfg["seed"])
            for _, group in groups
        ]
    )
    model = copy.deepcopy(run.model)
    history = pd.concat([train, val])
    kept = examples if settings["history"] == "examples" else chosen
    model.base.named_steps["features"].fit(history[history["nameDest"].isin(kept["nameDest"])])

    root = settings["root"]
    shutil.rmtree(Path(root) / run.run_id, ignore_errors=True)  # an earlier export of this run
    folder = registry.save(run.run_id, model, run.cfg, run.metrics, run.thresholds, root)
    registry.set_current(run.run_id, root)
    records = [
        {"txn": row[INPUT_FIELDS].to_dict(), **row[["isFraud", "score", "decision"]].to_dict()}
        for _, row in examples.iterrows()
    ]
    (folder / "examples.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    if settings["history"] == "threshold_rows":
        pool = chosen[INPUT_FIELDS + ["isFraud"]].assign(score=scores, decision=decisions)
        pool.to_parquet(folder / settings["pool_file"], index=False, compression="zstd")
    y, amounts, types = chosen["isFraud"], chosen["amount"], chosen["type"]
    cutoffs = np.union1d(
        threshold.candidates(scores, settings["cutoffs"]),
        [run.thresholds["block"], run.thresholds["review"]],
    )
    table = evaluate.cutoff_table(y, scores, amounts, types, cutoffs, run.cfg["costs"])
    table.to_csv(folder / "cutoffs.csv", index=False)
    points = evaluate.pr_points(y, scores, settings["curve_points"])
    points.to_csv(folder / "pr_curve.csv", index=False)
    logger.info("demo_exported", run_id=run.run_id, folder=str(folder), history=settings["history"])
    return folder


def final_test(cfg: dict[str, Any]) -> dict[str, float]:
    """Score the current run on the test steps once, with its saved model and thresholds.

    Nothing is fitted or tuned here. Validation and test steps are scored as one block, so payee
    history has no gap (as when validating), and only test rows are judged. A second call
    refuses: looking at the test set again and changing anything would make it a validation set.
    """
    artifacts, settings = cfg["paths"]["artifacts"], cfg["final_test"]
    run = registry.load(registry.current(artifacts), artifacts)
    if run.cfg.get("windows"):
        raise ValueError(f"Run {run.run_id} was retrained; its windows differ from the split")
    target = Path(artifacts) / run.run_id / settings["file"]
    if target.exists():
        raise FileExistsError(f"The test set was already scored once: {target}")

    _, val, test = time_split(_load_once(data_path(run.cfg)), run.cfg)
    block = pd.concat([val, test])
    scores = evaluate.fraud_scores(run.model, block)[(block["step"] > val["step"].max()).to_numpy()]
    y, amounts, types = test["isFraud"], test["amount"], test["type"]
    rule = evaluate.fraud_scores(evaluate.RuleBaseline(), test)
    rule_found = evaluate.decision_metrics(
        y, rule, amounts, types, {"block": 0.5, "review": 0.5}, cfg["costs"]
    )
    metrics = {
        "rows": len(test),
        "first_step": int(test["step"].min()),
        "last_step": int(test["step"].max()),
        **evaluate.metrics(y, scores, types),
        **evaluate.decision_metrics(y, scores, amounts, types, run.thresholds, cfg["costs"]),
        **evaluate.calibration_metrics(y, scores),
        **{f"rule_{name}": value for name, value in rule_found.items()},
    }
    metrics["pr_auc_low"], metrics["pr_auc_high"] = evaluate.bootstrap_range(
        y, scores, cfg["evaluation"]["bootstrap_rounds"], cfg["seed"]
    )
    timed = test.sample(min(len(test), settings["latency_rows"]), random_state=cfg["seed"])
    latency = [
        predict(row, artifacts)["latency_ms"] for row in timed[INPUT_FIELDS].to_dict("records")
    ]
    metrics["latency_ms_p50"], metrics["latency_ms_p95"] = (
        float(np.percentile(latency, 50)),
        float(np.percentile(latency, 95)),
    )

    target.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    start_mlflow(cfg)
    with mlflow.start_run(run_id=run.run_id):
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in metrics.items()})
    logger.info("test_scored", run_id=run.run_id, pr_auc=metrics["pr_auc"], cost=metrics["cost"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="fit and save the final model")
    parser.add_argument("--data", choices=["sample", "full"], help="override training.data")
    parser.add_argument("--demo", action="store_true", help="export the current run for the app")
    parser.add_argument("--test", action="store_true", help="score the test set once (phase 8)")
    options = parser.parse_args()
    settings = read_config()
    if options.data:
        settings["training"]["data"] = options.data
    if options.test:
        print(json.dumps(final_test(settings), indent=2))
    elif options.demo:
        print("wrote", export_demo(settings))
    elif options.final:
        print("run_id", final(settings))
    else:
        print(compare(settings).to_string())


if __name__ == "__main__":
    # Import by name, so saved classes belong to src.train and load anywhere.
    from src import train as module

    module.main()
