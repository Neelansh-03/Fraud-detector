"""Score one transaction. The API and the app both use this, so they cannot disagree.

Nothing here imports training tools, so serving needs only a few packages.
"""

import time
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import explain, registry
from src.log import get_logger

# What is known before the transaction happens. Nothing else is read.
INPUT_FIELDS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "nameDest"]


class PlattCalibrated:
    """Turn a model's scores into probabilities with a logistic curve."""

    def __init__(self, base: Any) -> None:
        self.base = base

    @staticmethod
    def _log_odds(scores: np.ndarray) -> np.ndarray:
        clipped = np.clip(scores, 1e-9, 1 - 1e-9)
        return np.log(clipped / (1 - clipped)).reshape(-1, 1)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PlattCalibrated":
        scores = self.base.predict_proba(X)[:, 1]
        self.curve_ = LogisticRegression(C=np.inf, max_iter=1000).fit(self._log_odds(scores), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.curve_.predict_proba(self._log_odds(self.base.predict_proba(X)[:, 1]))


logger = get_logger(__name__)


@lru_cache(maxsize=2)
def _load(root: str | None, run_id: str, stamp: tuple[int, int]) -> registry.SavedRun:
    started = time.perf_counter()
    run = registry.load(run_id, root)
    # Logged only on a real read: at start-up, or when the model file changed.
    seconds = round(time.perf_counter() - started, 2)
    logger.info("model_loaded", run_id=run_id, root=root, seconds=seconds)
    return run


def bundle_version(root: str | None) -> tuple[str, int, int]:
    """The current run id and its model file's stamp. It changes whenever either changes."""
    run_id = registry.current(root)
    return (run_id, *registry.stamp(run_id, root))


def current_run(root: str | None) -> registry.SavedRun:
    """The run in use. None means the configured artifacts folder.

    Kept in memory, but read again when the current run or its model file changes, so a running
    service never keeps an old model after an update.
    """
    run_id, written, size = bundle_version(root)
    return _load(root, run_id, (written, size))


def decide(score: float, thresholds: dict[str, float]) -> str:
    if score >= thresholds["block"]:
        return "block"
    return "review" if score >= thresholds["review"] else "allow"


def predict(txn: dict[str, Any], root: str | None = None) -> dict[str, Any]:
    """Score one raw transaction. Reasons are given only when it is blocked or reviewed."""
    started = time.perf_counter()
    run = current_run(root)
    row = {name: txn[name] for name in INPUT_FIELDS}
    score = float(run.model.predict_proba(pd.DataFrame([row]))[0, 1])
    decision = decide(score, run.thresholds)
    reasons = []
    if decision != "allow":
        reasons = explain.reasons(run.model, row, run.cfg["explain"]["top_k"])
    return {
        "score": score,
        "decision": decision,
        "reasons": reasons,
        "model_version": run.run_id,
        "latency_ms": (time.perf_counter() - started) * 1000,
    }
