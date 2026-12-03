"""Champion and challenger: train a candidate on newer data, compare it with the current model on
the same unseen rows, and promote it only if it is better by the rule in config.yaml.

Both models are scored as the service would score them (monitor.served_scores): each with its own
payee history plus the payments settled after it, and with its own thresholds. The test set
(steps after split.val_end up to split.test_end) is never read by either.

Use: python -m src.retrain [--dry-run] [--data sample|full]
"""

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from src import evaluate, registry, train
from src.load import read_config
from src.log import get_logger
from src.monitor import served_scores, settled_before
from src.split import in_ranges, touches_test

logger = get_logger(__name__)
WINDOWS = ("fit", "calibrate", "thresholds", "compare")


def check_windows(cfg: dict[str, Any]) -> None:
    """Raise unless the windows avoid the test set and follow each other in time.

    Calibration must start right after the last fit step, so the payee history has no gap, and
    thresholds right after calibration. The comparison comes after both.
    """
    settings = cfg["retrain"]
    fit, calibrate, thresholds, compare = (settings[name] for name in WINDOWS)
    every = [*fit, calibrate, thresholds, compare]
    if touches_test(every, cfg):
        raise ValueError(f"A retrain window reads the test set: {every}")
    if any(first > last for first, last in every):
        raise ValueError(f"A retrain window ends before it starts: {every}")
    if calibrate[0] != fit[-1][1] + 1 or thresholds[0] != calibrate[1] + 1:
        raise ValueError("Calibration must follow the fit, and thresholds the calibration")
    if compare[0] <= thresholds[1]:
        raise ValueError("The comparison must come after the rows the candidate learned from")


def candidate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The candidate's settings: the project's, with its own windows recorded."""
    settings = copy.deepcopy(cfg)
    settings["training"]["data"] = cfg["retrain"]["data"]
    settings["calibration"]["end"] = cfg["retrain"]["calibrate"][1]
    settings["windows"] = {name: cfg["retrain"][name] for name in WINDOWS}
    return settings


def judge(
    y: pd.Series, scores: Any, rows: pd.DataFrame, thresholds: dict[str, float], cfg: dict
) -> dict[str, float]:
    """PR-AUC with its 95% range, and what the model's own cut-offs cost on these rows."""
    found = evaluate.metrics(y, scores, rows["type"])
    found["pr_auc_low"], found["pr_auc_high"] = evaluate.bootstrap_range(
        y, scores, cfg["evaluation"]["bootstrap_rounds"], cfg["seed"]
    )
    decided = evaluate.decision_metrics(
        y, scores, rows["amount"], rows["type"], thresholds, cfg["costs"]
    )
    return {**found, **decided}


def better(current: dict[str, float], candidate: dict[str, float], min_gain: float) -> bool:
    """The rule: PR-AUC higher by at least min_gain, and total cost not higher."""
    return (
        candidate["pr_auc"] >= current["pr_auc"] + min_gain and candidate["cost"] <= current["cost"]
    )


def run(cfg: dict[str, Any], promote: bool = True) -> dict[str, Any]:
    """Fit the candidate, compare, save it, and set it current only if better and promote."""
    check_windows(cfg)
    settings, artifacts = cfg["retrain"], cfg["paths"]["artifacts"]
    candidate_cfg = candidate_config(cfg)
    data = train._load_once(train.data_path(candidate_cfg))
    step = data["step"]
    fit_rows = data[in_ranges(step, settings["fit"])]
    tuned = data[step.between(settings["calibrate"][0], settings["thresholds"][1])]
    compare = data[step.between(*settings["compare"])]

    current = registry.load(registry.current(artifacts), artifacts)
    fitted = train.fit_and_pick(candidate_cfg, fit_rows, tuned, settings["calibrate"][1])
    y = compare["isFraud"]
    first = settings["compare"][0]

    def scores(model: Any) -> Any:
        # As served: the model's own history plus every settled payment before the comparison,
        # except the test steps, which stay unread.
        return served_scores(model, settled_before(cfg, data, model, first), compare)

    results = {
        "current": judge(y, scores(current.model), compare, current.thresholds, cfg),
        "candidate": judge(y, scores(fitted.model), compare, fitted.thresholds, cfg),
    }
    won = better(results["current"], results["candidate"], settings["min_gain"])

    chosen = fitted.chosen
    metrics = {
        **evaluate.metrics(chosen["isFraud"], fitted.scores, chosen["type"]),
        **evaluate.decision_metrics(
            chosen["isFraud"],
            fitted.scores,
            chosen["amount"],
            chosen["type"],
            fitted.thresholds,
            cfg["costs"],
        ),
    }
    saved = {
        **fitted.thresholds,
        "unlimited_block": fitted.unlimited["block"],
        "unlimited_review": fitted.unlimited["review"],
    }
    train.start_mlflow(cfg)
    with mlflow.start_run(run_name="retrain") as active:
        run_id = active.info.run_id
        mlflow.log_params(
            {
                **{name: json.dumps(settings[name]) for name in WINDOWS},
                "data": settings["data"],
                "min_gain": settings["min_gain"],
                "current_run": current.run_id,
                "stage": "retrain",
            }
        )
        mlflow.log_metrics(
            {
                f"{who}_{name}": value
                for who, found in results.items()
                for name, value in found.items()
            }
        )
        mlflow.log_dict(candidate_cfg, "config.yaml")
        folder = registry.save(run_id, fitted.model, candidate_cfg, metrics, saved, artifacts)
        promoted = won and promote
        if promoted:
            registry.set_current(run_id, artifacts)
        mlflow.log_param("promoted", promoted)

    comparison = {
        "current_run": current.run_id,
        "candidate_run": run_id,
        "compare_steps": settings["compare"],
        "compare_rows": len(compare),
        "compare_frauds": int(y.sum()),
        "rule": f"PR-AUC at least {settings['min_gain']} higher and cost not higher",
        "candidate_better": won,
        "promoted": promoted,
        **results,
    }
    (folder / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    logger.info(
        "retrain_finished",
        candidate=run_id,
        current=current.run_id,
        candidate_pr_auc=results["candidate"]["pr_auc"],
        current_pr_auc=results["current"]["pr_auc"],
        candidate_better=won,
        promoted=promoted,
    )
    return comparison


def copy_to_demo(cfg: dict[str, Any], comparison: dict[str, Any]) -> Path:
    """Put the comparison beside the app bundle of the model that was judged."""
    target = Path(cfg["demo"]["root"]) / comparison["current_run"]
    if not target.exists():
        raise FileNotFoundError(f"No app bundle for run {comparison['current_run']}")
    path = target / cfg["retrain"]["demo_file"]
    path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="compare, but never promote")
    parser.add_argument("--data", choices=["sample", "full"], help="override retrain.data")
    parser.add_argument(
        "--demo", action="store_true", help="copy the comparison into the judged model's app bundle"
    )
    options = parser.parse_args()
    cfg = read_config()
    if options.data:
        cfg["retrain"]["data"] = options.data
    found = run(cfg, promote=not options.dry_run)
    for who in ("current", "candidate"):
        result = found[who]
        print(
            f"{who:9} PR-AUC {result['pr_auc']:.4f} "
            f"({result['pr_auc_low']:.4f}-{result['pr_auc_high']:.4f}), "
            f"cost {result['cost']:,.0f}, frauds flagged {result.get('flag_recall', 0):.1%}"
        )
    print("candidate better:", found["candidate_better"], "| promoted:", found["promoted"])
    print("candidate run", found["candidate_run"])
    if options.demo:
        print("copied to", copy_to_demo(cfg, found))


if __name__ == "__main__":
    main()
