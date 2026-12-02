import pandas as pd
import pytest

from src import train, tune
from src.load import load, read_config
from src.split import time_split


@pytest.fixture
def tune_cfg(train_cfg: dict) -> dict:
    train_cfg["tuning"] = {
        "trials": 3,
        "fold_ends": [30, 45],
        "fold_length": 15,
        "space": {"num_leaves": [7, 15], "learning_rate": [0.05, 0.1]},
    }
    return train_cfg


def test_folds_never_overlap_and_stay_in_order(tune_cfg: dict) -> None:
    training, _, _ = time_split(load(train.data_path(tune_cfg)), tune_cfg)
    for (fit_rows, check_rows), end in zip(tune.folds(training, tune_cfg), [30, 45]):
        assert fit_rows["step"].max() <= end < check_rows["step"].min()
        assert check_rows["step"].max() <= end + 15


def test_folds_may_not_reach_past_training(tune_cfg: dict) -> None:
    tune_cfg["tuning"]["fold_ends"] = [55]
    with pytest.raises(ValueError, match="past the training period"):
        tune.folds(pd.DataFrame({"step": []}), tune_cfg)


def test_first_trial_is_the_current_settings(tune_cfg: dict) -> None:
    trials = tune.trial_settings(tune_cfg)
    assert trials[0] == tune_cfg["models"]["lightgbm"]
    assert len(trials) == 3
    assert trials == tune.trial_settings(tune_cfg)


def test_search_scores_every_trial(tune_cfg: dict) -> None:
    table = tune.search(tune_cfg)
    assert len(table) == 3
    assert table["mean_pr_auc"].is_monotonic_decreasing


def test_project_folds_fit_inside_training() -> None:
    cfg = read_config()
    settings = cfg["tuning"]
    assert max(settings["fold_ends"]) + settings["fold_length"] <= cfg["split"]["train_end"]
    assert cfg["split"]["train_end"] < cfg["calibration"]["end"] < cfg["split"]["val_end"]
