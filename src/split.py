"""Split transactions by time, never at random."""

from typing import Any

import pandas as pd


def time_split(
    df: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, val and test. Steps after test_end are the live period."""
    train_end = cfg["split"]["train_end"]
    val_end = cfg["split"]["val_end"]
    test_end = cfg["split"]["test_end"]
    if not 0 < train_end < val_end < test_end:
        raise ValueError(f"Split steps must increase: {train_end}, {val_end}, {test_end}")
    step = df["step"]
    train = df[step <= train_end]
    val = df[(step > train_end) & (step <= val_end)]
    test = df[(step > val_end) & (step <= test_end)]
    return train, val, test


def in_ranges(step: pd.Series, ranges: list[list[int]]) -> pd.Series:
    """True for steps inside any [first, last] range, ends included.

    Example: steps 1..6 with ranges [[1, 2], [5, 5]] -> True, True, False, False, True, False.
    """
    inside = pd.Series(False, index=step.index)
    for first, last in ranges:
        inside |= step.between(first, last)
    return inside


def touches_test(ranges: list[list[int]], cfg: dict[str, Any]) -> bool:
    """Whether any [first, last] range shares a step with the test set."""
    test_first, test_last = cfg["split"]["val_end"] + 1, cfg["split"]["test_end"]
    return any(first <= test_last and last >= test_first for first, last in ranges)
