import numpy as np
import pytest

from src import threshold

COSTS = {
    "false_block": 500,
    "review": 50,
    "max_block_share": 1.0,
    "max_review_share": 1.0,
    "grid": 300,
}


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    y = (rng.random(60) < 0.2).astype(int)
    scores = np.round(np.clip(0.4 * y + rng.random(60) * 0.6, 0, 1), 2)
    return y, scores, rng.uniform(100, 5000, 60)


def slow_best(y: np.ndarray, scores: np.ndarray, amounts: np.ndarray, costs: dict) -> float:
    cutoffs = threshold.candidates(scores, costs["grid"])
    best = np.inf
    for block in cutoffs:
        for review in cutoffs:
            blocked = (scores >= block).mean()
            reviewed = ((scores >= review) & (scores < block)).mean()
            if (
                block >= review
                and blocked <= costs["max_block_share"]
                and reviewed <= costs["max_review_share"]
            ):
                best = min(best, threshold.total_cost(y, scores, amounts, block, review, costs))
    return best


def test_total_cost_matches_hand_count() -> None:
    # Block >= 0.8: one normal (500). Review 0.5-0.8: two rows (100). Allow: one fraud of 900.
    y = np.array([0, 1, 0, 1, 0])
    scores = np.array([0.9, 0.6, 0.5, 0.2, 0.1])
    amounts = np.array([10.0, 20.0, 30.0, 900.0, 40.0])
    assert threshold.total_cost(y, scores, amounts, 0.8, 0.5, COSTS) == 500 + 100 + 900


def test_candidates_are_high_to_low_and_start_with_nobody() -> None:
    cutoffs = threshold.candidates(np.array([0.1, 0.5, 0.9]), 300)
    assert cutoffs[0] == np.inf
    assert cutoffs.tolist() == sorted(cutoffs, reverse=True)
    assert set(cutoffs[1:]) == {0.1, 0.5, 0.9}


def test_pick_matches_a_slow_loop(data: tuple) -> None:
    best = threshold.pick(*data, COSTS)
    assert threshold.total_cost(*data, best["block"], best["review"], COSTS) == pytest.approx(
        slow_best(*data, COSTS)
    )


@pytest.mark.parametrize(("block_share", "review_share"), [(0.05, 0.1), (0.0, 0.2), (0.1, 0.0)])
def test_pick_respects_limits(data: tuple, block_share: float, review_share: float) -> None:
    costs = {**COSTS, "max_block_share": block_share, "max_review_share": review_share}
    y, scores, amounts = data
    best = threshold.pick(y, scores, amounts, costs)
    blocked = scores >= best["block"]
    reviewed = (scores >= best["review"]) & ~blocked
    assert best["block"] >= best["review"]
    assert blocked.mean() <= block_share
    assert reviewed.mean() <= review_share
    assert threshold.total_cost(*data, best["block"], best["review"], costs) == pytest.approx(
        slow_best(*data, costs)
    )


def test_pick_allows_everyone_when_there_is_no_fraud(data: tuple) -> None:
    _, scores, amounts = data
    best = threshold.pick(np.zeros(len(scores), dtype=int), scores, amounts, COSTS)
    assert (scores >= best["review"]).sum() == 0
