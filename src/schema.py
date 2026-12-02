"""The only place that defines what a valid transaction table looks like."""

import pandera.pandas as pa

COLUMN_TYPES: dict[str, str] = {
    "step": "int64",
    "type": "str",
    "amount": "float64",
    "nameOrig": "str",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "str",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int64",
    "isFlaggedFraud": "int64",
}

TRANSACTION_TYPES: list[str] = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
ID_PATTERN = r"^[CM]\d+$"

_CHECKS: dict[str, pa.Check] = {
    "step": pa.Check.ge(1),
    "type": pa.Check.isin(TRANSACTION_TYPES),
    "amount": pa.Check.ge(0),
    "nameOrig": pa.Check.str_matches(ID_PATTERN),
    "oldbalanceOrg": pa.Check.ge(0),
    "newbalanceOrig": pa.Check.ge(0),
    "nameDest": pa.Check.str_matches(ID_PATTERN),
    "oldbalanceDest": pa.Check.ge(0),
    "newbalanceDest": pa.Check.ge(0),
    "isFraud": pa.Check.isin([0, 1]),
    "isFlaggedFraud": pa.Check.isin([0, 1]),
}

# strict: unexpected columns fail. coerce=False: wrong types fail, never repaired.
TRANSACTIONS = pa.DataFrameSchema(
    {
        name: pa.Column(dtype, _CHECKS[name], nullable=False)
        for name, dtype in COLUMN_TYPES.items()
    },
    strict=True,
    coerce=False,
)
