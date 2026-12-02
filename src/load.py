"""Read transaction data and reject anything that breaks the schema."""

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.schema import COLUMN_TYPES, TRANSACTIONS


def read_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def load(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet file; raise if it does not match the schema."""
    path = Path(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path, dtype=COLUMN_TYPES)
    elif path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")
    return TRANSACTIONS.validate(df)


def convert(cfg: dict[str, Any]) -> pd.DataFrame:
    """Write the raw CSV as Parquet and check that nothing changed."""
    raw = load(cfg["paths"]["raw_csv"])
    target = Path(cfg["paths"]["parquet"])
    target.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(target, index=False, compression=cfg["parquet"]["compression"])
    saved = load(target)
    pd.testing.assert_frame_equal(raw, saved, check_exact=True)
    return saved


if __name__ == "__main__":
    print(f"Converted and validated {len(convert(read_config())):,} rows")
