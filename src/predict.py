"""Score one transaction. The API and the app both use this, so they cannot disagree.

Nothing here imports training tools, so serving needs only a few packages.
"""

import json
import threading
import time
from functools import lru_cache
from pathlib import Path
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
# Where settled payments are kept between restarts. None (the default, used by the app) means
# no history is added. The API sets it at start-up from serving.history_path.
HISTORY_PATH: str | None = None
_history_lock = threading.Lock()  # requests run in threads; one writer at a time


def builder_of(model: Any) -> Any:
    """The feature builder inside a saved model, calibrated or not."""
    base = getattr(model, "base", model)
    return base.named_steps["features"].named_steps["features"]


def _read_history(path: str) -> pd.DataFrame | None:
    file = Path(path)
    if not file.exists():
        return None
    lines = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]
    return pd.DataFrame(lines, columns=INPUT_FIELDS) if lines else None


@lru_cache(maxsize=2)
def _load(
    root: str | None, run_id: str, stamp: tuple[int, int], history: str | None
) -> registry.SavedRun:
    started = time.perf_counter()
    run = registry.load(run_id, root)
    added = 0
    if history and (rows := _read_history(history)) is not None:
        added = builder_of(run.model).add_history(rows)  # a reload keeps settled payments
    # Logged only on a real read: at start-up, or when the model file changed.
    seconds = round(time.perf_counter() - started, 2)
    logger.info("model_loaded", run_id=run_id, root=root, seconds=seconds, history_rows=added)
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
    return _load(root, run_id, (written, size), HISTORY_PATH)


def remember(txns: list[dict[str, Any]], root: str | None = None) -> int:
    """Add settled payments to the payee history of the run in use; return how many were new.

    Scoring never changes history: only payments that really happened belong in it, and the
    payment ledger reports those. With HISTORY_PATH set they are also written to that file.
    """
    rows = pd.DataFrame([{name: txn[name] for name in INPUT_FIELDS} for txn in txns])
    with _history_lock:
        added = builder_of(current_run(root).model).add_history(rows)
        if HISTORY_PATH and added:
            path = Path(HISTORY_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                file.writelines(json.dumps(row) + "\n" for row in rows.to_dict("records"))
    return added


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
