"""Build the development sample by choosing whole payees, not random rows."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.load import load, read_config


def build(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Keep every row of a seeded fraction of payees, in original order."""
    payees = df["nameDest"].drop_duplicates().sort_values()
    chosen = payees.sample(
        frac=cfg["sample"]["payee_fraction"], random_state=cfg["seed"]
    )
    return df[df["nameDest"].isin(chosen)].reset_index(drop=True)


def main() -> None:
    cfg = read_config()
    df = load(cfg["paths"]["parquet"])
    sample = build(df, cfg)
    target = Path(cfg["paths"]["sample"])
    target.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(target, index=False, compression=cfg["parquet"]["compression"])
    saved = load(target)
    print(f"Saved and validated {len(saved):,} of {len(df):,} rows ({len(saved) / len(df):.2%})")


if __name__ == "__main__":
    main()
