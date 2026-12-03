import numpy as np
import pandas as pd
import pytest

from src import evaluate


class FixedScores:
    def __init__(self, scores: list[float]) -> None:
        self.scores = np.array(scores)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([1 - self.scores, self.scores])


X = pd.DataFrame(
    {"type": ["TRANSFER", "TRANSFER", "CASH_OUT", "PAYMENT"], "isFlaggedFraud": [1, 0, 0, 0]}
)
Y = pd.Series([1, 0, 1, 0])


def test_perfect_scores() -> None:
    result = evaluate.report(FixedScores([0.9, 0.1, 0.8, 0.2]), X, Y)
    assert result["pr_auc"] == 1.0
    assert result["recall_at_90_precision"] == 1.0
    assert (result["frauds"], result["base_rate"]) == (2, 0.5)
    assert "accuracy" not in result


def test_types_without_fraud_are_left_out() -> None:
    result = evaluate.report(FixedScores([0.9, 0.1, 0.8, 0.2]), X, Y)
    assert "pr_auc_PAYMENT" not in result
    assert result["pr_auc_TRANSFER"] == 1.0


def test_rule_matches_hand_count() -> None:
    # 1 flagged row, which is fraud: half the frauds at precision 1, the rest at 2 of 4.
    result = evaluate.report(evaluate.RuleBaseline(), X, Y)
    assert result["pr_auc"] == pytest.approx(0.5 * 1.0 + 0.5 * 0.5)
    assert result["recall_at_90_precision"] == 0.5


def test_bootstrap_range_surrounds_the_score_and_repeats() -> None:
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 400))
    scores = y.to_numpy() * 0.5 + rng.random(400)
    low, high = evaluate.bootstrap_range(y, scores, 100, 1)
    assert low < evaluate.average_precision_score(y, scores) < high
    assert (low, high) == evaluate.bootstrap_range(y, scores, 100, 1)


def test_comparison_table_is_best_first() -> None:
    table = evaluate.comparison_table(
        [{"model": "a", "pr_auc": 0.1}, {"model": "b", "pr_auc": 0.3}]
    )
    assert table["model"].tolist() == ["b", "a"]


def test_pr_figure_has_one_line() -> None:
    figure = evaluate.pr_figure(Y, np.array([0.9, 0.1, 0.8, 0.2]), "t")
    assert len(figure.axes[0].lines) == 1


def test_decision_metrics_match_a_hand_count() -> None:
    y, scores = pd.Series([0, 1, 0, 1, 0]), np.array([0.9, 0.6, 0.5, 0.2, 0.1])
    amounts = pd.Series([10.0, 20.0, 30.0, 900.0, 40.0])
    costs = {"false_block": 500, "review": 50}
    found = evaluate.decision_metrics(
        y, scores, amounts, pd.Series(["TRANSFER"] * 5), {"block": 0.8, "review": 0.5}, costs
    )
    assert (found["block_normal"], found["review_frauds"], found["missed_frauds"]) == (1, 1, 1)
    assert found["cost"] == 500 + 100 + 900
    assert found["cost_allow_all"] == 920
    assert found["flag_recall"] == 0.5


def test_calibration_metrics() -> None:
    found = evaluate.calibration_metrics(pd.Series([1, 0, 0, 0]), np.array([0.5, 0.2, 0.1, 0.2]))
    assert found["expected_frauds"] == pytest.approx(1.0)
    assert found["real_frauds"] == 1


def test_calibration_figure_has_one_line_per_model_and_a_reference() -> None:
    rng = np.random.default_rng(0)
    figure = evaluate.calibration_figure(
        pd.Series(rng.integers(0, 2, 500)),
        {"raw": rng.random(500), "calibrated": rng.random(500)},
        5,
    )
    assert len(figure.axes[0].lines) == 3
