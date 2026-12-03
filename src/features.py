"""The one feature pipeline, used for training and serving alike.

Rule: no honest feature uses information from after the transaction. History
counts use strictly earlier steps, because order inside a step is unknown.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.schema import TRANSACTION_TYPES

FEATURE_SETS = ("honest", "with_balance_errors")
HISTORY_COLUMNS = ["step", "nameOrig", "nameDest"]


def hour_of_day(step: pd.Series, hours_per_day: int) -> pd.Series:
    """Worked example: step 1 -> 1, step 24 -> 0, step 25 -> 1."""
    return step % hours_per_day


def share_of_balance_sent(
    amount: pd.Series, old_balance: pd.Series, zero_balance_share: float
) -> pd.Series:
    """amount / old_balance, or zero_balance_share where old_balance is 0.

    Example: amount 50, balance 200 -> 0.25; amount 50, balance 0 -> zero_balance_share.
    The result must never be NaN or infinite.
    """
    has_balance = old_balance > 0
    # where() blanks zero balances first, so nothing is ever divided by zero
    share = amount / old_balance.where(has_balance)
    return share.where(has_balance, zero_balance_share)


def payee_received_count(
    row_payee: np.ndarray,
    row_step: np.ndarray,
    hist_payee: np.ndarray,
    hist_step: np.ndarray,
) -> np.ndarray:
    """For each row: how many history rows have the same payee and an earlier step.

    Payees are integer codes 0, 1, 2, ... History may be in any order.
    Example: history of payee 7 at steps 2, 5, 5, 9; a row for payee 7 at step 5 -> 1.
    """
    size = max(row_step.max(), hist_step.max()) + 1
    history = np.sort(hist_payee * size + hist_step)
    payee_start = row_payee * size
    # side="left" stops before entries at the row's own step
    return np.searchsorted(history, payee_start + row_step, side="left") - np.searchsorted(
        history, payee_start, side="left"
    )


def payee_new_senders(
    row_payee: np.ndarray,
    row_step: np.ndarray,
    first_payee: np.ndarray,
    first_step: np.ndarray,
    window: int,
) -> np.ndarray:
    """For each row: first-time senders to the payee in steps [t - window, t - 1].

    first_payee and first_step hold one entry per sender-payee pair: the step of
    that sender's first payment to that payee. Order is arbitrary.
    Example: window 24, first payments at steps 1, 10, 30; a row at step 30 -> 1.
    """
    size = max(row_step.max(), first_step.max()) + 1
    history = np.sort(first_payee * size + first_step)
    payee_start = row_payee * size
    # never below 0, or the window would reach into the previous payee's numbers
    window_start = np.maximum(row_step - window, 0)
    return np.searchsorted(history, payee_start + row_step, side="left") - np.searchsorted(
        history, payee_start + window_start, side="left"
    )


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Turn raw transactions into a feature table. Fitting stores payee history.

    X must be one continuous period. To transform a later period, include every
    row between the fitted data and that period, or payee counts will be too low.
    """

    def __init__(
        self,
        feature_set: str,
        hours_per_day: int,
        new_sender_window: int,
        zero_balance_share: float,
        share_cap: float | None,
        use_hour: bool,
    ) -> None:
        self.feature_set = feature_set
        self.hours_per_day = hours_per_day
        self.new_sender_window = new_sender_window
        self.zero_balance_share = zero_balance_share
        self.share_cap = share_cap
        self.use_hour = use_hour

    def fit(self, X: pd.DataFrame, y: object = None) -> "FeatureBuilder":
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {self.feature_set}")
        # Rows grouped by payee: payee i owns rows payee_start_[i] to payee_start_[i + 1].
        codes, self.payees_ = pd.factorize(X["nameDest"])
        order = np.argsort(codes, kind="stable")
        self.history_ = X[HISTORY_COLUMNS].iloc[order].reset_index(drop=True)
        self.payee_start_ = np.concatenate([[0], np.cumsum(np.bincount(codes))])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(
            {
                "type": X["type"],
                "amount": X["amount"],
                "log_amount": np.log1p(X["amount"]),
                "share_of_balance_sent": share_of_balance_sent(
                    X["amount"], X["oldbalanceOrg"], self.zero_balance_share
                ).clip(upper=self.share_cap),
                "sender_balance_zero": (X["oldbalanceOrg"] == 0).astype(int),
                "empties_sender": (X["amount"] >= X["oldbalanceOrg"]).astype(int),
            },
            index=X.index,
        )
        if self.use_hour:
            features["hour"] = hour_of_day(X["step"], self.hours_per_day)
        features["payee_received_count"], features["payee_new_senders"] = self._payee_features(X)
        if self.feature_set == "with_balance_errors":
            features["sender_balance_error"] = (
                X["oldbalanceOrg"] - X["amount"] - X["newbalanceOrig"]
            )
            features["payee_balance_error"] = (
                X["oldbalanceDest"] + X["amount"] - X["newbalanceDest"]
            )
        return features

    @property
    def history_end_(self) -> int:
        """The last step of the fitted history."""
        if not hasattr(self, "_history_end"):
            self._history_end = int(self.history_["step"].max()) if len(self.history_) else 0
        return self._history_end

    def add_history(self, rows: pd.DataFrame) -> int:
        """Remember transactions that happened after the fitted data; return how many were new.

        For serving: the payment ledger reports settled payments, so later payee counts include
        them. Rows at or before history_end_ are already known and are skipped, and so is a row
        sent twice (same step, sender, payee and amount). The strictly-earlier rule in the
        counting functions still decides what each later row may see.
        """
        if not hasattr(self, "added_"):
            self.added_: dict[str, list[tuple[int, str]]] = {}  # payee -> (step, sender)
            self.added_keys_: set[tuple[int, str, str, float]] = set()
        new = 0
        for step, sender, payee, amount in rows[
            ["step", "nameOrig", "nameDest", "amount"]
        ].itertuples(index=False):
            key = (int(step), str(sender), str(payee), float(amount))
            if key[0] <= self.history_end_ or key in self.added_keys_:
                continue
            self.added_keys_.add(key)
            self.added_.setdefault(key[2], []).append((key[0], key[1]))
            new += 1
        return new

    def _stored_rows(self, payees: np.ndarray) -> pd.DataFrame:
        """The stored rows of these payees only, without reading the rest, plus added ones."""
        found = self.payees_.get_indexer(payees)
        found = found[found >= 0]
        starts = self.payee_start_[found]
        sizes = self.payee_start_[found + 1] - starts
        # 0, 1, 2, ... shifted so that each payee's run begins at its own start
        shift = np.repeat(starts - (np.cumsum(sizes) - sizes), sizes)
        stored = self.history_.iloc[np.arange(sizes.sum()) + shift]
        added = [
            (step, sender, payee)
            for payee in payees
            for step, sender in getattr(self, "added_", {}).get(payee, ())
        ]
        if not added:
            return stored
        extra = pd.DataFrame(added, columns=HISTORY_COLUMNS).astype(stored.dtypes.to_dict())
        return pd.concat([stored, extra], ignore_index=True)

    def _payee_features(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        # Stored rows from before this period, plus this period itself. The
        # strictly-earlier rule inside each function handles the rest.
        stored = self._stored_rows(X["nameDest"].unique())
        stored = stored[stored["step"] < X["step"].min()]
        history = pd.concat([stored, X[HISTORY_COLUMNS]], ignore_index=True)
        first = history.sort_values("step").drop_duplicates(["nameDest", "nameOrig"])

        payees = pd.Index(history["nameDest"].unique())
        row_payee = payees.get_indexer(X["nameDest"])
        row_step = X["step"].to_numpy()
        received = payee_received_count(
            row_payee, row_step, payees.get_indexer(history["nameDest"]), history["step"].to_numpy()
        )
        new_senders = payee_new_senders(
            row_payee,
            row_step,
            payees.get_indexer(first["nameDest"]),
            first["step"].to_numpy(),
            self.new_sender_window,
        )
        return received, new_senders


def build_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Return the unfitted feature pipeline described by the config."""
    settings = cfg["features"]
    encode_type = ColumnTransformer(
        [("type", OneHotEncoder(categories=[TRANSACTION_TYPES], sparse_output=False), ["type"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline(
        [
            (
                "features",
                FeatureBuilder(
                    settings["set"],
                    settings["hours_per_day"],
                    settings["new_sender_window"],
                    settings["zero_balance_share"],
                    settings["share_cap"],
                    settings["use_hour"],
                ),
            ),
            ("encode_type", encode_type),
        ]
    )
