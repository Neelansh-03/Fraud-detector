import pandas as pd
import pytest

from src.load import read_config
from src.split import in_ranges, time_split, touches_test


@pytest.fixture
def split_cfg() -> dict:
    return {"split": {"train_end": 30, "val_end": 50, "test_end": 60}}


def test_parts_are_in_time_order_without_overlap(
    transactions: pd.DataFrame, split_cfg: dict
) -> None:
    train, val, test = time_split(transactions, split_cfg)
    assert (train["step"].min(), train["step"].max()) == (1, 30)
    assert (val["step"].min(), val["step"].max()) == (31, 50)
    assert (test["step"].min(), test["step"].max()) == (51, 60)


def test_live_rows_are_left_out(transactions: pd.DataFrame, split_cfg: dict) -> None:
    parts = time_split(transactions, split_cfg)
    assert sum(len(part) for part in parts) == 60
    assert transactions["step"].max() > 60


def test_row_order_does_not_matter(transactions: pd.DataFrame, split_cfg: dict) -> None:
    shuffled = transactions.sample(frac=1, random_state=0)
    for expected, actual in zip(
        time_split(transactions, split_cfg), time_split(shuffled, split_cfg)
    ):
        assert set(expected.index) == set(actual.index)


@pytest.mark.parametrize("ends", [(50, 30, 60), (30, 30, 60), (30, 60, 50), (0, 30, 60)])
def test_bad_boundaries_raise(transactions: pd.DataFrame, ends: tuple) -> None:
    cfg = {"split": dict(zip(["train_end", "val_end", "test_end"], ends))}
    with pytest.raises(ValueError, match="must increase"):
        time_split(transactions, cfg)


def test_project_config_keeps_eda_and_leakage_inside_training() -> None:
    cfg = read_config()
    assert cfg["leakage"]["fit_end"] < cfg["eda"]["max_step"] <= cfg["split"]["train_end"]


def test_in_ranges_includes_both_ends() -> None:
    step = pd.Series([1, 2, 3, 4, 5, 6])
    assert in_ranges(step, [[1, 2], [5, 5]]).tolist() == [True, True, False, False, True, False]


@pytest.mark.parametrize(
    ("ranges", "touches"),
    [
        ([[1, 384], [409, 600]], False),
        ([[1, 385]], True),
        ([[408, 410]], True),
        ([[390, 395]], True),
    ],
)
def test_touches_test_finds_any_shared_step(ranges: list, touches: bool) -> None:
    cfg = {"split": {"train_end": 336, "val_end": 384, "test_end": 408}}
    assert touches_test(ranges, cfg) is touches
