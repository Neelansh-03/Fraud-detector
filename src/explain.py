"""Explain scores with SHAP values computed by LightGBM itself."""

from typing import Any

import numpy as np
import pandas as pd

from src.load import read_config

TYPE_PREFIX = "type_"
RAISES = "raises"


def top_reasons(
    contributions: dict[str, float],
    values: dict[str, Any],
    k: int,
    texts: dict[str, str],
) -> list[tuple[str, str, str]]:
    """Return up to k reasons as (feature, "raises", plain text), strongest first.

    contributions: feature -> SHAP value; positive raises the fraud score.
    values: feature -> the value to put into the text.
    texts: feature -> template such as "sent {value:.0%} of balance".
    Only features that raised the score may appear. Use
    texts[feature].format(value=values[feature]) for the text.
    """
    raising = [(value, name) for name, value in contributions.items() if value > 0]
    strongest = sorted(raising, reverse=True)[:k]
    return [(name, RAISES, texts[name].format(value=values[name])) for _, name in strongest]


def _parts(model: Any) -> tuple[Any, Any, Any]:
    """Features, scaler and LightGBM model inside a saved model or a plain pipeline."""
    steps = getattr(model, "base", model).named_steps
    return steps["features"], steps["scale"], steps["model"]


def contributions(
    model: Any, X: pd.DataFrame, keep: np.ndarray | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SHAP value of every feature for every row, and the unscaled feature values."""
    features, scaler, booster = _parts(model)
    values = features.transform(X)  # the whole period, so payee history has no gap
    if keep is not None:
        values = values.iloc[keep]
    raw = booster.predict(scaler.transform(values), pred_contrib=True)
    shap = pd.DataFrame(np.asarray(raw)[:, :-1], columns=values.columns, index=values.index)
    return shap, values


def group(shap: pd.DataFrame, merge: dict[str, str]) -> pd.DataFrame:
    """Add up columns that belong together: the one-hot types, and merged names."""
    names = {
        c: "type" if c.startswith(TYPE_PREFIX) else merge.get(c, c) for c in shap.columns
    }
    return shap.T.groupby(names, sort=False).sum().T


def global_importance(
    model: Any, X: pd.DataFrame, merge: dict[str, str], rows: int, seed: int
) -> pd.Series:
    """Mean absolute SHAP value per feature over sampled rows, largest first."""
    keep = np.random.default_rng(seed).permutation(len(X))[:rows]
    shap, _ = contributions(model, X, keep)
    return group(shap, merge).abs().mean().sort_values(ascending=False)


def reasons(model: Any, txn: dict[str, Any], k: int = 3) -> list[tuple[str, str, str]]:
    """Top reasons for one raw transaction."""
    settings = read_config()["explain"]
    row = pd.DataFrame([txn])
    shap, features = contributions(model, row)
    grouped = group(shap, settings["merge"]).iloc[0].to_dict()
    values = {**features.iloc[0].to_dict(), "type": txn["type"]}
    return top_reasons(grouped, values, k, settings["texts"])
