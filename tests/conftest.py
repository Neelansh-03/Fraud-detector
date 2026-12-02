from pathlib import Path

import pandas as pd
import pytest

from src.schema import COLUMN_TYPES


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Made-up rows: 40 payees, payee i receives (i % 3) + 1 payments."""
    rows = []
    for payee in range(40):
        for _ in range(payee % 3 + 1):
            n = len(rows)
            rows.append(
                [n + 1, "TRANSFER", 10.5, f"C{n}", 100.0, 89.5, f"C9{payee}", 0.0, 10.5, n % 2, 0]
            )
    return pd.DataFrame(rows, columns=list(COLUMN_TYPES)).astype(COLUMN_TYPES)


@pytest.fixture
def cfg(tmp_path: Path) -> dict:
    return {
        "paths": {
            "raw_csv": str(tmp_path / "raw.csv"),
            "parquet": str(tmp_path / "processed" / "data.parquet"),
            "sample": str(tmp_path / "sample" / "data.parquet"),
        },
        "parquet": {"compression": "zstd"},
        "sample": {"payee_fraction": 0.25},
        "seed": 42,
    }
