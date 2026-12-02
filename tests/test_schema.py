import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from src.schema import TRANSACTIONS


def test_valid_data_passes(transactions: pd.DataFrame) -> None:
    assert len(TRANSACTIONS.validate(transactions)) == len(transactions)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("step", 0),
        ("type", "GIFT"),
        ("amount", -1.0),
        ("amount", None),
        ("nameOrig", "X1"),
        ("oldbalanceOrg", -1.0),
        ("newbalanceOrig", -1.0),
        ("nameDest", "M"),
        ("nameDest", None),
        ("oldbalanceDest", -1.0),
        ("newbalanceDest", -1.0),
        ("isFraud", 2),
        ("isFlaggedFraud", 2),
    ],
)
def test_bad_value_raises(transactions: pd.DataFrame, column: str, value: object) -> None:
    transactions.loc[0, column] = value
    with pytest.raises(SchemaError):
        TRANSACTIONS.validate(transactions)


def test_missing_column_raises(transactions: pd.DataFrame) -> None:
    with pytest.raises(SchemaError):
        TRANSACTIONS.validate(transactions.drop(columns="amount"))


def test_extra_column_raises(transactions: pd.DataFrame) -> None:
    with pytest.raises((SchemaError, SchemaErrors)):
        TRANSACTIONS.validate(transactions.assign(extra=1))


def test_wrong_type_raises(transactions: pd.DataFrame) -> None:
    with pytest.raises(SchemaError):
        TRANSACTIONS.validate(transactions.astype({"step": "float64"}))
