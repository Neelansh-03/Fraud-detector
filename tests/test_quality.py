"""The quality gate CI runs on every push: a worse or broken model must not ship."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from src import predict, registry
from src.load import read_config


def test_the_served_model_ranks_fraud_well_enough() -> None:
    """Score every pool row with the committed demo model, as the app would, in one batch."""
    cfg = read_config()
    root = cfg["demo"]["root"]
    pool = pd.read_parquet(Path(root) / registry.current(root) / cfg["demo"]["pool_file"])
    scores = predict.current_run(root).model.predict_proba(pool[predict.INPUT_FIELDS])[:, 1]
    pr_auc = average_precision_score(pool["isFraud"], scores)
    assert pr_auc >= cfg["quality"]["min_pr_auc"], f"PR-AUC {pr_auc:.3f} is below the minimum"
    # The same rows were scored at export time; any difference means scoring code changed.
    pd.testing.assert_series_equal(pd.Series(scores, name="score"), pool["score"])
