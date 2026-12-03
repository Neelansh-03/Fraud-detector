from pathlib import Path

import joblib
import numpy as np
import pytest

from src import registry, train
from src.evaluate import fraud_scores
from src.load import load
from src.split import time_split


def test_saved_model_gives_identical_scores(train_cfg: dict, tmp_path: Path) -> None:
    rows, val, _ = time_split(load(train.data_path(train_cfg)), train_cfg)
    model = train.fit_model(train_cfg, rows)
    registry.save(
        "run1", model, train_cfg, {"pr_auc": 0.5}, {"block": 0.9, "review": 0.1}, tmp_path
    )
    saved = registry.load("run1", tmp_path)
    np.testing.assert_array_equal(fraud_scores(model, val), fraud_scores(saved.model, val))
    assert saved.cfg == train_cfg
    assert saved.metrics == {"pr_auc": 0.5}
    assert saved.thresholds == {"block": 0.9, "review": 0.1}


def test_current_run(tmp_path: Path) -> None:
    registry.save("run1", "model", {}, {}, {}, tmp_path)
    registry.set_current("run1", tmp_path)
    assert registry.current(tmp_path) == "run1"


def test_current_must_exist(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        registry.set_current("missing", tmp_path)


def test_a_run_is_never_overwritten(tmp_path: Path) -> None:
    registry.save("run1", "model", {}, {}, {}, tmp_path)
    with pytest.raises(FileExistsError):
        registry.save("run1", "model", {}, {}, {}, tmp_path)


def test_stamp_changes_when_the_model_file_is_replaced(tmp_path: Path) -> None:
    registry.save("run1", "model", {}, {}, {}, tmp_path)
    before = registry.stamp("run1", tmp_path)
    joblib.dump("a different model", tmp_path / "run1" / "model.joblib")
    assert registry.stamp("run1", tmp_path) != before
