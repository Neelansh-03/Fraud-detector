"""Judge every model the same way. Accuracy is never reported."""

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, precision_recall_curve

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


def pr_figure(y: pd.Series, scores: np.ndarray, title: str) -> Figure:
    precision, recall, _ = precision_recall_curve(y, scores)
    figure = Figure(figsize=(6, 4))
    axis = figure.subplots()
    axis.plot(recall, precision, color="#2a78d6", linewidth=2)
    axis.set(title=title, xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02))
    return figure


def comparison_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per run, best PR-AUC first."""
    return pd.DataFrame(results).sort_values("pr_auc", ascending=False).reset_index(drop=True)
