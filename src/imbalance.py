"""Ways to handle rare fraud. Call with training rows only, after features are built."""

from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from sklearn.utils.class_weight import compute_sample_weight

METHODS = ("none", "class_weight", "undersample", "smotenc")


def apply(
    X: pd.DataFrame, y: pd.Series, method: str, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.Series, Any]:
    """Return rows, labels and sample weights (None when no weights are used)."""
    settings = cfg["imbalance"]
    if method not in METHODS:
        raise ValueError(f"Unknown imbalance method: {method}")
    if method == "none":
        return X, y, None
    if method == "class_weight":
        return X, y, compute_sample_weight("balanced", y)
    if method == "undersample":
        sampler = RandomUnderSampler(
            sampling_strategy=settings["undersample_ratio"], random_state=cfg["seed"]
        )
    else:
        # Columns with at most two values are categories, so they stay whole.
        categorical = [i for i, name in enumerate(X.columns) if X[name].nunique() <= 2]
        sampler = SMOTENC(
            categorical_features=categorical,
            sampling_strategy=settings["smote_ratio"],
            k_neighbors=settings["smote_neighbors"],
            random_state=cfg["seed"],
        )
    X_new, y_new = sampler.fit_resample(X, y)
    return X_new, y_new, None
