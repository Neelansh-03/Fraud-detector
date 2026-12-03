import numpy as np
import pandas as pd
import pytest

from src import explain, train
from src.load import load, read_config
from src.split import time_split

TEXTS = {"a": "a is {value:.0%}", "b": "b is {value:.0f}", "c": "c is {value}", "d": "d is {value}"}


@pytest.fixture
def fitted(train_cfg: dict) -> tuple:
    rows, _, _ = time_split(load(train.data_path(train_cfg)), train_cfg)
    return train.fit_model(train_cfg, rows), rows


def test_top_reasons_are_strongest_first_and_worded() -> None:
    found = explain.top_reasons(
        {"a": 0.2, "b": 0.9, "c": 0.1, "d": -5.0}, {"a": 0.98, "b": 40.4, "c": 1, "d": 2}, 2, TEXTS
    )
    assert found == [("b", "raises", "b is 40"), ("a", "raises", "a is 98%")]


def test_top_reasons_leave_out_features_that_do_not_raise_the_score() -> None:
    found = explain.top_reasons(
        {"a": 0.5, "b": 0.0, "c": -0.3}, {"a": 0.5, "b": 1, "c": 1}, 3, TEXTS
    )
    assert [reason[0] for reason in found] == ["a"]


def test_group_adds_types_and_merged_names() -> None:
    shap = pd.DataFrame({"type_A": [1.0], "type_B": [2.0], "amount": [3.0], "log_amount": [4.0]})
    grouped = explain.group(shap, {"log_amount": "amount"})
    assert grouped.iloc[0].to_dict() == {"type": 3.0, "amount": 7.0}


def test_shap_values_add_up_to_the_model_output(fitted: tuple) -> None:
    model, rows = fitted
    shap, _ = explain.contributions(model, rows)
    features, scaler, booster = explain._parts(model)
    X = scaler.transform(features.transform(rows))
    full = np.asarray(booster.predict(X, pred_contrib=True))
    margin = booster.predict(X, raw_score=True)
    np.testing.assert_allclose(shap.sum(axis=1).to_numpy() + full[:, -1], margin, atol=1e-6)


def test_global_importance_is_sorted(fitted: tuple) -> None:
    importance = explain.global_importance(*fitted, {"log_amount": "amount"}, 50, 0)
    assert importance.is_monotonic_decreasing
    assert "type" in importance.index


def test_reasons_for_one_raw_transaction(fitted: tuple) -> None:
    model, rows = fitted
    found = explain.reasons(model, rows.iloc[-1].to_dict(), k=3)
    assert len(found) <= 3
    known = set(read_config()["explain"]["texts"])
    assert all(name in known and direction == "raises" and text for name, direction, text in found)
