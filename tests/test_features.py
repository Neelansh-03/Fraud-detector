import numpy as np
import pandas as pd
import pytest

from src.features import (
    FeatureBuilder,
    build_pipeline,
    hour_of_day,
    payee_new_senders,
    payee_received_count,
    share_of_balance_sent,
)

WINDOW = 24


@pytest.fixture
def feature_cfg() -> dict:
    return {
        "features": {
            "set": "honest",
            "hours_per_day": 24,
            "new_sender_window": WINDOW,
            "zero_balance_share": 0.0,
            "share_cap": 1.0,
            "use_hour": False,
        }
    }


@pytest.fixture
def busy(transactions: pd.DataFrame) -> pd.DataFrame:
    """The shared rows, rearranged so payees repeat within and across steps."""
    rng = np.random.default_rng(0)
    busy = transactions.copy()
    busy["step"] = np.sort(rng.integers(1, 60, len(busy)))
    busy["nameDest"] = [f"C9{n}" for n in rng.integers(0, 6, len(busy))]
    return busy


# ---- the functions ----


def test_hour_of_day() -> None:
    assert hour_of_day(pd.Series([1, 23, 24, 25]), 24).tolist() == [1, 23, 0, 1]


def test_share_of_balance_sent() -> None:
    share = share_of_balance_sent(
        pd.Series([50.0, 50.0, 300.0]), pd.Series([200.0, 0.0, 200.0]), 0.0
    )
    assert share.tolist() == [0.25, 0.0, 1.5]


def test_share_of_balance_sent_uses_the_given_value_for_zero_balance() -> None:
    share = share_of_balance_sent(pd.Series([50.0, 0.0]), pd.Series([0.0, 0.0]), -1.0)
    assert share.tolist() == [-1.0, -1.0]


def test_payee_received_count_uses_strictly_earlier_steps() -> None:
    hist_payee = np.array([7, 7, 3, 7, 7])
    hist_step = np.array([9, 5, 1, 2, 5])
    counts = payee_received_count(
        np.array([7, 7, 7, 3, 3, 4]), np.array([2, 5, 6, 1, 2, 9]), hist_payee, hist_step
    )
    assert list(counts) == [0, 1, 3, 0, 1, 0]


def test_payee_new_senders_uses_window_before_the_row() -> None:
    counts = payee_new_senders(
        np.array([7, 7, 7, 3]),
        np.array([30, 25, 31, 30]),
        np.array([7, 7, 7]),
        np.array([30, 1, 10]),
        WINDOW,
    )
    assert list(counts) == [1, 2, 2, 0]


def test_history_functions_match_a_slow_loop() -> None:
    rng = np.random.default_rng(1)
    row_payee, row_step = rng.integers(0, 8, 200), rng.integers(1, 80, 200)
    hist_payee, hist_step = rng.integers(0, 8, 300), rng.integers(1, 80, 300)
    received = payee_received_count(row_payee, row_step, hist_payee, hist_step)
    recent = payee_new_senders(row_payee, row_step, hist_payee, hist_step, WINDOW)
    for i, (payee, step) in enumerate(zip(row_payee, row_step)):
        earlier = hist_step[(hist_payee == payee) & (hist_step < step)]
        assert received[i] == len(earlier)
        assert recent[i] == (earlier >= step - WINDOW).sum()


# ---- the pipeline ----


def test_output_is_numeric_and_finite(busy: pd.DataFrame, feature_cfg: dict) -> None:
    out = build_pipeline(feature_cfg).fit_transform(busy)
    assert len(out) == len(busy)
    assert np.isfinite(out.to_numpy(dtype=float)).all()
    assert {"type_TRANSFER", "type_PAYMENT", "payee_received_count"} <= set(out.columns)


def test_zero_balance_row_is_handled(busy: pd.DataFrame, feature_cfg: dict) -> None:
    busy["oldbalanceOrg"] = 0.0
    out = build_pipeline(feature_cfg).fit_transform(busy)
    assert (out["share_of_balance_sent"] == 0.0).all()
    assert (out["sender_balance_zero"] == 1).all()


@pytest.mark.parametrize(("cap", "expected"), [(1.0, 1.0), (None, 5.0)])
def test_share_cap(
    busy: pd.DataFrame, feature_cfg: dict, cap: float | None, expected: float
) -> None:
    busy["amount"], busy["oldbalanceOrg"] = 500.0, 100.0
    feature_cfg["features"]["share_cap"] = cap
    out = build_pipeline(feature_cfg).fit_transform(busy)
    assert (out["share_of_balance_sent"] == expected).all()


def test_future_rows_do_not_change_earlier_features(busy: pd.DataFrame, feature_cfg: dict) -> None:
    early = busy[busy["step"] <= 30]
    full = build_pipeline(feature_cfg).fit_transform(busy).loc[early.index]
    alone = build_pipeline(feature_cfg).fit_transform(early)
    pd.testing.assert_frame_equal(full, alone)


def test_after_the_fact_columns_do_not_change_honest_features(
    busy: pd.DataFrame, feature_cfg: dict
) -> None:
    changed = busy.assign(newbalanceOrig=999.0, newbalanceDest=999.0, isFraud=1, isFlaggedFraud=1)
    pipeline = build_pipeline(feature_cfg)
    pd.testing.assert_frame_equal(pipeline.fit_transform(busy), pipeline.fit_transform(changed))


def test_later_period_counts_fitted_history(busy: pd.DataFrame, feature_cfg: dict) -> None:
    late = busy[busy["step"] > 30]
    pipeline = build_pipeline(feature_cfg).fit(busy[busy["step"] <= 30])
    full = build_pipeline(feature_cfg).fit_transform(busy).loc[late.index]
    pd.testing.assert_frame_equal(pipeline.transform(late), full)


def test_history_lookup_matches_reading_the_whole_history(
    busy: pd.DataFrame, feature_cfg: dict
) -> None:
    early, late = busy[busy["step"] <= 30], busy[busy["step"] > 30]
    builder = build_pipeline(feature_cfg).fit(early).named_steps["features"]
    for rows in [late, late.tail(1), late.sample(frac=1, random_state=0)]:
        out = builder.transform(rows)
        everything = pd.concat([early, rows])
        for i, row in rows.iterrows():
            earlier = everything[
                (everything["nameDest"] == row["nameDest"]) & (everything["step"] < row["step"])
            ]
            first = earlier.groupby("nameOrig")["step"].min()
            assert out.loc[i, "payee_received_count"] == len(earlier)
            assert out.loc[i, "payee_new_senders"] == (first >= row["step"] - WINDOW).sum()


def test_one_row_with_unseen_payee(busy: pd.DataFrame, feature_cfg: dict) -> None:
    pipeline = build_pipeline(feature_cfg).fit(busy)
    row = busy.tail(1).assign(step=100, nameDest="M12345")
    out = pipeline.transform(row)
    assert out["payee_received_count"].iloc[0] == 0
    assert out["payee_new_senders"].iloc[0] == 0


def test_balance_errors_only_in_the_comparison_set(busy: pd.DataFrame, feature_cfg: dict) -> None:
    honest = build_pipeline(feature_cfg).fit_transform(busy)
    feature_cfg["features"]["set"] = "with_balance_errors"
    leaky = build_pipeline(feature_cfg).fit_transform(busy)
    assert set(leaky.columns) - set(honest.columns) == {
        "sender_balance_error",
        "payee_balance_error",
    }


@pytest.mark.parametrize("use_hour", [False, True])
def test_hour_is_only_used_when_asked_for(
    busy: pd.DataFrame, feature_cfg: dict, use_hour: bool
) -> None:
    feature_cfg["features"]["use_hour"] = use_hour
    out = build_pipeline(feature_cfg).fit_transform(busy)
    assert ("hour" in out.columns) is use_hour


def test_unknown_feature_set_raises(busy: pd.DataFrame, feature_cfg: dict) -> None:
    feature_cfg["features"]["set"] = "typo"
    with pytest.raises(ValueError, match="Unknown feature set"):
        build_pipeline(feature_cfg).fit(busy)


# ---- history added while serving ----


def fitted_builder(rows: pd.DataFrame, feature_cfg: dict) -> FeatureBuilder:
    return build_pipeline(feature_cfg).fit(rows).named_steps["features"]


def test_added_history_gives_the_training_features_row_by_row(
    busy: pd.DataFrame, feature_cfg: dict
) -> None:
    early, late = busy[busy["step"] <= 30], busy[busy["step"] > 30]
    builder = fitted_builder(early, feature_cfg)
    full = fitted_builder(busy, feature_cfg).transform(busy).loc[late.index]
    assert builder.add_history(late) == len(late)
    one_at_a_time = pd.concat([builder.transform(late.loc[[i]]) for i in late.index])
    pd.testing.assert_frame_equal(one_at_a_time, full)


def test_a_payment_never_counts_itself_or_its_own_step(
    busy: pd.DataFrame, feature_cfg: dict
) -> None:
    builder = fitted_builder(busy[busy["step"] <= 30], feature_cfg)
    row = busy.tail(1).assign(step=70, nameDest="C999", nameOrig="C5000")
    before = builder.transform(row)
    builder.add_history(row.assign(nameOrig="C5001"))  # same step, another sender
    pd.testing.assert_frame_equal(builder.transform(row), before)
    later = row.assign(step=71)
    assert builder.transform(later)["payee_received_count"].iloc[0] == 1
    assert builder.transform(later)["payee_new_senders"].iloc[0] == 1


def test_known_and_repeated_rows_are_added_once(busy: pd.DataFrame, feature_cfg: dict) -> None:
    early, late = busy[busy["step"] <= 30], busy[busy["step"] > 30]
    builder = fitted_builder(early, feature_cfg)
    assert builder.history_end_ == early["step"].max()
    assert builder.add_history(early) == 0  # already learned from
    assert builder.add_history(late) == len(late)
    assert builder.add_history(late) == 0  # sent twice


def test_added_rows_change_only_their_payees(busy: pd.DataFrame, feature_cfg: dict) -> None:
    builder = fitted_builder(busy[busy["step"] <= 30], feature_cfg)
    probe = busy.tail(2).assign(step=90, nameDest=["C90", "C91"])
    before = builder.transform(probe)
    builder.add_history(busy.tail(1).assign(step=80, nameDest="C90", nameOrig="C7000"))
    after = builder.transform(probe)
    assert after["payee_received_count"].tolist() == [
        before["payee_received_count"].iloc[0] + 1,
        before["payee_received_count"].iloc[1],
    ]
