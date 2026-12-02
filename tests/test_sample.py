import pandas as pd

from src.sample import build


def test_sample_keeps_fraction_of_payees(transactions: pd.DataFrame, cfg: dict) -> None:
    assert build(transactions, cfg)["nameDest"].nunique() == 10


def test_chosen_payees_are_complete(transactions: pd.DataFrame, cfg: dict) -> None:
    sample = build(transactions, cfg)
    full_counts = transactions["nameDest"].value_counts()
    for payee, count in sample["nameDest"].value_counts().items():
        assert count == full_counts[payee]


def test_order_is_preserved(transactions: pd.DataFrame, cfg: dict) -> None:
    assert build(transactions, cfg)["step"].is_monotonic_increasing


def test_same_seed_gives_same_sample(transactions: pd.DataFrame, cfg: dict) -> None:
    pd.testing.assert_frame_equal(build(transactions, cfg), build(transactions, cfg))


def test_different_seed_gives_different_sample(transactions: pd.DataFrame, cfg: dict) -> None:
    other = build(transactions, {**cfg, "seed": 7})
    assert not build(transactions, cfg).equals(other)
