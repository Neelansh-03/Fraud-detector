"""Judge every model the same way. Accuracy is never reported."""

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve

from src.threshold import total_cost

MIN_PRECISION = 0.90


class RuleBaseline:
    """The simulator's own rule, shaped like a model."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        flagged = X["isFlaggedFraud"].to_numpy(dtype=float)
        return np.column_stack([1 - flagged, flagged])


def fraud_scores(model: Any, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def metrics(y: pd.Series, scores: np.ndarray, types: pd.Series) -> dict[str, float]:
    precision, recall, _ = precision_recall_curve(y, scores)
    result = {
        "pr_auc": float(average_precision_score(y, scores)),
        "recall_at_90_precision": float(recall[precision >= MIN_PRECISION].max()),
        "frauds": int(y.sum()),
        "base_rate": float(y.mean()),
    }
    for kind in sorted(types.unique()):
        inside = (types == kind).to_numpy()
        if y[inside].sum() > 0:
            result[f"pr_auc_{kind}"] = float(average_precision_score(y[inside], scores[inside]))
    return result


def report(model: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Score X with the model and return the metrics. X must be one continuous period."""
    return metrics(y, fraud_scores(model, X), X["type"])


def bootstrap_range(
    y: pd.Series, scores: np.ndarray, rounds: int, seed: int
) -> tuple[float, float]:
    """95% range of PR-AUC, from rescoring redrawn copies of the rows."""
    rng = np.random.default_rng(seed)
    labels = y.to_numpy()
    values = []
    for _ in range(rounds):
        rows = rng.integers(0, len(labels), len(labels))
        if labels[rows].any():
            values.append(average_precision_score(labels[rows], scores[rows]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def decision_metrics(
    y: pd.Series,
    scores: np.ndarray,
    amounts: pd.Series,
    types: pd.Series,
    thresholds: dict[str, float],
    costs: dict[str, Any],
) -> dict[str, float]:
    """What the block and review cut-offs do: counts, precision, recall, cost, recall by type."""
    fraud, amount = y.to_numpy() == 1, amounts.to_numpy()
    blocked = scores >= thresholds["block"]
    reviewed = (scores >= thresholds["review"]) & ~blocked
    flagged = blocked | reviewed
    result = {
        "block_frauds": int((blocked & fraud).sum()),
        "block_normal": int((blocked & ~fraud).sum()),
        "review_frauds": int((reviewed & fraud).sum()),
        "review_normal": int((reviewed & ~fraud).sum()),
        "missed_frauds": int((~flagged & fraud).sum()),
        "allowed_normal": int((~flagged & ~fraud).sum()),
        "cost": total_cost(
            fraud.astype(int), scores, amount, thresholds["block"], thresholds["review"], costs
        ),
        "cost_allow_all": float(amount[fraud].sum()),
    }
    if blocked.any():
        result["block_precision"] = float(fraud[blocked].mean())
    if flagged.any():
        result["flag_precision"] = float(fraud[flagged].mean())
    if fraud.any():
        result["block_recall"] = float(blocked[fraud].mean())
        result["flag_recall"] = float(flagged[fraud].mean())
    for kind in sorted(types.unique()):
        inside = (types == kind).to_numpy() & fraud
        if inside.any():
            result[f"flag_recall_{kind}"] = float(flagged[inside].mean())
    return result


def calibration_metrics(y: pd.Series, scores: np.ndarray) -> dict[str, float]:
    """Predicted against real frauds; a calibrated model predicts about the real count."""
    return {
        "expected_frauds": float(scores.sum()),
        "real_frauds": int(y.sum()),
        "brier": float(brier_score_loss(y, scores)),
    }


def calibration_figure(y: pd.Series, named_scores: dict[str, np.ndarray], bins: int) -> Figure:
    """Predicted probability against the real fraud rate, in bins of the highest-scored 1%."""
    figure = Figure(figsize=(6, 4))
    axis = figure.subplots()
    for (name, scores), colour in zip(named_scores.items(), ["#2a78d6", "#eb6834"]):
        top = np.argsort(-scores)[: max(len(scores) // 100, bins)]
        groups = np.array_split(top, bins)
        predicted = [scores[g].mean() for g in groups]
        real = [y.to_numpy()[g].mean() for g in groups]
        axis.plot(predicted, real, "o-", color=colour, linewidth=2, label=name)
    axis.plot([0, 1], [0, 1], color="#999999", linewidth=1, label="perfect")
    axis.set(title="Calibration, top 1% of scores", xlabel="predicted", ylabel="real fraud rate")
    axis.legend(frameon=False)
    return figure


def pr_figure(y: pd.Series, scores: np.ndarray, title: str) -> Figure:
    precision, recall, _ = precision_recall_curve(y, scores)
    figure = Figure(figsize=(6, 4))
    axis = figure.subplots()
    axis.plot(recall, precision, color="#2a78d6", linewidth=2)
    axis.set(title=title, xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02))
    return figure


def pr_points(y: pd.Series, scores: np.ndarray, points: int) -> pd.DataFrame:
    """The precision-recall curve thinned to about this many points, dense at the top scores."""
    precision, recall, _ = precision_recall_curve(y, scores)
    keep = len(recall) - np.unique(np.geomspace(1, len(recall), points).astype(int))
    return pd.DataFrame({"recall": recall[keep], "precision": precision[keep]})


def cutoff_table(
    y: pd.Series,
    scores: np.ndarray,
    amounts: pd.Series,
    types: pd.Series,
    cutoffs: np.ndarray,
    costs: dict[str, Any],
) -> pd.DataFrame:
    """What every pair of cut-offs (block >= review) does, one row per pair."""
    return pd.DataFrame(
        [
            {"block": block, "review": review}
            | decision_metrics(y, scores, amounts, types, {"block": block, "review": review}, costs)
            for block in cutoffs
            for review in cutoffs
            if block >= review
        ]
    )


def comparison_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per run, best PR-AUC first."""
    return pd.DataFrame(results).sort_values("pr_auc", ascending=False).reset_index(drop=True)
