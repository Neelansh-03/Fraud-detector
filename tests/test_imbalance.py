import numpy as np
import pandas as pd
import pytest

from src import imbalance

CFG = {
    "imbalance": {"undersample_ratio": 0.2, "smote_ratio": 0.2, "smote_neighbors": 3},
    "seed": 42,
}


@pytest.fixture
def rare() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {"amount": rng.normal(size=300), "flag": rng.integers(0, 2, 300).astype(float)}
    )
    return X, pd.Series([1] * 10 + [0] * 290)


def test_none_changes_nothing(rare: tuple) -> None:
    X, y, weights = imbalance.apply(*rare, "none", CFG)
    assert X is rare[0] and y is rare[1] and weights is None


def test_class_weight_gives_each_class_equal_total(rare: tuple) -> None:
    X, y, weights = imbalance.apply(*rare, "class_weight", CFG)
    assert len(X) == 300
    assert weights[y == 1].sum() == pytest.approx(weights[y == 0].sum())


def test_undersample_keeps_every_fraud(rare: tuple) -> None:
    _, y, _ = imbalance.apply(*rare, "undersample", CFG)
    assert (y.sum(), (y == 0).sum()) == (10, 50)


def test_smotenc_adds_frauds_and_keeps_flags_whole(rare: tuple) -> None:
    X, y, _ = imbalance.apply(*rare, "smotenc", CFG)
    assert (y.sum(), (y == 0).sum()) == (58, 290)
    assert set(X["flag"]) == {0.0, 1.0}


@pytest.mark.parametrize("method", ["undersample", "smotenc"])
def test_same_seed_gives_same_rows(rare: tuple, method: str) -> None:
    first, second = imbalance.apply(*rare, method, CFG), imbalance.apply(*rare, method, CFG)
    pd.testing.assert_frame_equal(first[0], second[0])


def test_unknown_method_raises(rare: tuple) -> None:
    with pytest.raises(ValueError, match="Unknown imbalance method"):
        imbalance.apply(*rare, "typo", CFG)
