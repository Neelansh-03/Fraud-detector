from pathlib import Path

import pandas as pd
import pytest
from pandera.errors import SchemaError

from src.load import convert, load, read_config


def test_convert_round_trip(transactions: pd.DataFrame, cfg: dict) -> None:
    transactions.to_csv(cfg["paths"]["raw_csv"], index=False)
    converted = convert(cfg)
    pd.testing.assert_frame_equal(converted, transactions)
    pd.testing.assert_frame_equal(load(cfg["paths"]["parquet"]), transactions)


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_load_rejects_bad_data(transactions: pd.DataFrame, tmp_path: Path, suffix: str) -> None:
    transactions.loc[0, "amount"] = -1.0
    path = tmp_path / f"bad{suffix}"
    if suffix == ".csv":
        transactions.to_csv(path, index=False)
    else:
        transactions.to_parquet(path, index=False)
    with pytest.raises(SchemaError):
        load(path)


def test_load_rejects_unknown_file_type() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        load("data.txt")


def test_project_config_has_required_settings() -> None:
    cfg = read_config()
    assert set(cfg["paths"]) >= {"raw_csv", "parquet", "sample"}
    assert 0 < cfg["sample"]["payee_fraction"] < 1
    assert cfg["eda"]["max_step"] >= 1
