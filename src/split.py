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
