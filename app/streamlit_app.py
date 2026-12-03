"""The demo UI. It shows what predict() and the exported files say; it computes no scores."""

import json
import re
import sys
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Streamlit puts app/ on the import path; src/ sits one level up.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.load import read_config
from src.predict import bundle_version, current_run, predict
from src.schema import ID_PATTERN, TRANSACTION_TYPES

CFG = read_config()
ROOT = CFG["demo"]["root"]
LINE = "#2a78d6"
REFERENCE_COLOR = "#f47230"  # training values beside live ones (LINE)
CAVEAT = "Synthetic PaySim mobile-money data, not real UPI data."
# How a random transaction may be drawn from the pool.
DRAWS = {
    "Any": lambda rows: rows,
    "Fraud only": lambda rows: rows[rows["isFraud"] == 1],
    "Flagged only": lambda rows: rows[rows["decision"] != "allow"],
}


def bundle_file(name: str) -> Path:
    return Path(ROOT) / current_run(ROOT).run_id / name


# The bundle's files are written together, so the model file's stamp stands for all of them.
# Passing it to the cached readers makes them read again after a new export.


@st.cache_data
def _examples(version: tuple) -> list[dict[str, Any]]:
    return json.loads(bundle_file("examples.json").read_text(encoding="utf-8"))


@st.cache_data
def _table(name: str, version: tuple) -> pd.DataFrame:
    return pd.read_csv(bundle_file(name))


@st.cache_resource
def _pool(version: tuple) -> pd.DataFrame | None:
    """Every transaction of the threshold steps, if the bundle has them. Shared, never changed."""
    path = bundle_file(CFG["demo"]["pool_file"])
    return pd.read_parquet(path) if path.exists() else None


def examples() -> list[dict[str, Any]]:
    return _examples(bundle_version(ROOT))


def table(name: str) -> pd.DataFrame:
    return _table(name, bundle_version(ROOT))


def pool() -> pd.DataFrame | None:
    return _pool(bundle_version(ROOT))


def use_example() -> None:
    st.session_state.pop("drawn", None)


def draw() -> None:
    """Pick one row uniformly at random from the chosen part of the pool."""
    # Read the choice now: a value passed in would be the one from the last redraw.
    rows = DRAWS[st.session_state["draw_kind"]](pool())
    number = st.session_state.get("draws", 0) + 1
    picked = rows.iloc[[np.random.default_rng().integers(len(rows))]].to_dict("records")[0]
    st.session_state["draws"] = number
    st.session_state["drawn"] = {
        "key": f"draw{number}",
        "txn": {name: picked[name] for name in examples()[0]["txn"]},
        "isFraud": picked["isFraud"],
    }


def example_name(number: int) -> str:
    txn, fraud = examples()[number]["txn"], examples()[number]["isFraud"]
    kind = "fraud" if fraud else "normal"
    return f"{number + 1}. {txn['type']} of {txn['amount']:,.2f} (really {kind})"


def cutoff_name(value: float) -> str:
    return "nobody" if value == float("inf") else f"{value:.6f}"


def score_page() -> None:
    st.header("Score a transaction")
    number = st.selectbox(
        "Start from an example (optional)",
        range(len(examples())),
        format_func=example_name,
        on_change=use_example,
    )
    if pool() is not None:
        st.radio("Or try a random transaction", list(DRAWS), horizontal=True, key="draw_kind")
        st.button("Random transaction", on_click=draw)
        st.caption(
            f"Only {pool()['isFraud'].mean():.2%} of these transactions are fraud, "
            "so Fraud only and Flagged only show far more fraud than real traffic has."
        )
    source = st.session_state.get("drawn") or {"key": f"example{number}", **examples()[number]}
    start, key = source["txn"], source["key"]
    st.caption("Change any field below, then press Score, to try your own transaction.")
    # Keys change with the source, so the form refills.
    with st.form(f"form{key}"):
        left, right = st.columns(2)
        kind = left.selectbox(
            "Type", TRANSACTION_TYPES, TRANSACTION_TYPES.index(start["type"]), key=f"type{key}"
        )
        amount = right.number_input(
            "Amount", min_value=0.0, value=float(start["amount"]), key=f"amount{key}"
        )
        balance = left.number_input(
            "Sender balance before",
            min_value=0.0,
            value=float(start["oldbalanceOrg"]),
            key=f"balance{key}",
        )
        step = right.number_input(
            "Step (hour number)",
            1,
            CFG["serving"]["max_step"],
            int(start["step"]),
            key=f"step{key}",
        )
        sender = left.text_input("Sender id", start["nameOrig"], key=f"sender{key}")
        payee = right.text_input("Payee id", start["nameDest"], key=f"payee{key}")
        pressed = st.form_submit_button("Score")
    st.caption(
        "A payee with no earlier payments in this demo has no history here, so it counts as new."
    )
    if not pressed:
        return

    bad = [
        n
        for n, v in [("Sender id", sender), ("Payee id", payee)]
        if not re.fullmatch(ID_PATTERN, v)
    ]
    if bad:
        st.error(f"{' and '.join(bad)} must be C or M followed by digits, such as C123.")
        return
    txn = {
        "step": step,
        "type": kind,
        "amount": amount,
        "nameOrig": sender,
        "oldbalanceOrg": balance,
        "nameDest": payee,
    }
    result = predict(txn, ROOT)
    columns = st.columns(3)
    columns[0].metric("Decision", result["decision"].upper())
    columns[1].metric("Fraud probability", f"{result['score']:.4%}")
    columns[2].metric("Latency", f"{result['latency_ms']:.0f} ms")
    if result["reasons"]:
        st.subheader("Why")
        st.markdown("\n".join(f"- {text}" for _, _, text in result["reasons"]))
    if txn == start:
        st.write("What really happened:", "**fraud**" if source["isFraud"] else "**normal**")
    st.caption(f"Model {result['model_version']}")


def line_chart(data: pd.DataFrame, x: alt.X, y: alt.Y) -> None:
    chart = alt.Chart(data).mark_line(color=LINE, strokeWidth=2).encode(x=x, y=y)
    # Wide invisible points make the tooltip easy to reach.
    hover = chart.mark_point(size=200, opacity=0).encode(tooltip=[x.shorthand, y.shorthand])
    st.altair_chart(chart + hover, width="stretch")


def report_page() -> None:
    st.header("Model report")
    run = current_run(ROOT)
    found, thresholds = run.metrics, run.thresholds
    st.caption(
        f"Validation steps {run.cfg['calibration']['end'] + 1} to {run.cfg['split']['val_end']}. "
        "The cut-offs were chosen on these same rows, so the results are slightly optimistic. "
        "The test set is untouched until the end of the project."
    )
    top = st.columns(3)
    top[0].metric("PR-AUC", f"{found['pr_auc']:.3f}")
    top[1].metric("Frauds in the data", f"{found['frauds']:,}")
    top[2].metric("Share that is fraud", f"{found['base_rate']:.4%}")

    st.subheader("Precision and recall")
    line_chart(
        table("pr_curve.csv"),
        alt.X("recall:Q", scale=alt.Scale(domain=[0, 1])),
        alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1])),
    )

    st.subheader("Move the cut-offs")
    pairs = table("cutoffs.csv")
    options = sorted(pairs["block"].unique())
    block = st.select_slider("Block at or above", options, thresholds["block"], cutoff_name)
    review = st.select_slider("Review at or above", options, thresholds["review"], cutoff_name)
    if review > block:
        st.error("The review cut-off must not be above the block cut-off.")
        return
    same_block = pairs[pairs["block"] == block].assign(
        recall=lambda t: (t["block_frauds"] + t["review_frauds"]) / found["frauds"]
    )
    row = same_block[same_block["review"] == review].iloc[0]
    cells = st.columns(4)
    cells[0].metric("Frauds caught", f"{row['recall']:.1%}")
    cells[1].metric("Normal blocked", f"{row['block_normal']:,.0f}")
    cells[2].metric("Normal reviewed", f"{row['review_normal']:,.0f}")
    cells[3].metric("Cost (millions)", f"{row['cost'] / 1e6:,.1f}")
    st.caption(f"Allowing everything would cost {found['cost_allow_all'] / 1e6:,.1f} million.")
    st.caption(
        "The starting cut-offs also obey limits on how many rows may be blocked and reviewed."
    )

    finite = same_block[same_block["review"] != float("inf")].assign(
        cost_millions=lambda t: t["cost"] / 1e6
    )
    cutoff = alt.X(
        "review:Q",
        scale=alt.Scale(type="log"),
        title="review cut-off (log scale)",
        axis=alt.Axis(grid=False),
    )
    left, right = st.columns(2)
    with left:
        line_chart(finite, cutoff, alt.Y("cost_millions:Q", title="cost (millions)"))
    with right:
        line_chart(finite, cutoff, alt.Y("recall:Q", title="share of frauds caught"))
    with st.expander("Table"):
        st.dataframe(same_block, hide_index=True)


@st.cache_data
def _json(name: str, version: tuple) -> dict[str, Any] | None:
    path = bundle_file(name)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def bundle_json(name: str) -> dict[str, Any] | None:
    return _json(name, bundle_version(ROOT))


def bar_chart(data: pd.DataFrame, x: alt.X, y: alt.Y, tooltip: list) -> None:
    chart = (
        alt.Chart(data).mark_bar(color=LINE, cornerRadiusEnd=4).encode(x=x, y=y, tooltip=tooltip)
    )
    st.altair_chart(chart.properties(height=220), width="stretch")


def shares_chart(found: dict[str, Any]) -> None:
    """Reference and live share in each bin of one input, side by side."""
    shares = pd.DataFrame(
        {
            "bin": found["bins"] * 2,
            "share": found["reference_share"] + found["live_share"],
            "period": ["training"] * len(found["bins"]) + ["live"] * len(found["bins"]),
        }
    )
    colors = alt.Scale(domain=["training", "live"], range=[REFERENCE_COLOR, LINE])
    chart = (
        alt.Chart(shares)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("bin:N", sort=found["bins"], title=None, axis=alt.Axis(labelAngle=-30)),
            xOffset=alt.XOffset("period:N", sort=["training", "live"]),
            y=alt.Y("share:Q", title="share of rows", axis=alt.Axis(format="%")),
            color=alt.Color("period:N", scale=colors, title=None, legend=alt.Legend(orient="top")),
            tooltip=["bin", "period", alt.Tooltip("share:Q", format=".2%")],
        )
    )
    st.altair_chart(chart.properties(height=280), width="stretch")
    with st.expander("Table"):
        st.dataframe(shares.pivot(index="bin", columns="period", values="share").loc[found["bins"]])


def monitoring_page() -> None:
    st.header("Monitoring")
    report = bundle_json(CFG["monitor"]["demo_file"])
    if report is None:
        st.info("No drift report in this bundle yet. Run: python -m src.monitor --demo")
        return
    st.caption(
        f"Live steps {report['live_steps'][0]} to {report['live_steps'][1]} were replayed through "
        f"the API and compared with what the model learned from ({report['reference']['features']}"
        "). PSI below 0.1 is stable, 0.1 to 0.25 is worth watching, 0.25 or more is a real shift."
    )
    if "history" in report:
        history = report["history"]
        st.caption(
            f"Payee history: the model's own up to step {history['model_history_ends']}, then "
            "every settled payment reported to the API, except test steps "
            f"{history['missing_steps'][0]} to {history['missing_steps'][1]}, which stay unread."
        )
    live_rate = report["live_frauds"] / report["live_rows"]
    columns = st.columns(4)
    columns[0].metric("Live transactions", f"{report['live_rows']:,}")
    columns[1].metric("Live fraud rate", f"{live_rate:.2%}")
    columns[2].metric("Inputs in alert", len(report["alerts"]))
    columns[3].metric("Retraining advised", "yes" if report["retrain_recommended"] else "no")
    st.caption(f"Fraud rate in training: {report['reference']['fraud_rate']:.3%}.")

    st.subheader("Drift by input")
    inputs = {**report["features"], "score": report["score"]}
    drift = pd.DataFrame(
        [
            {"input": name, "PSI": found["psi"], "status": found["status"]}
            for name, found in inputs.items()
        ]
    ).sort_values("PSI", ascending=False)
    st.dataframe(
        drift, hide_index=True, column_config={"PSI": st.column_config.NumberColumn(format="%.3f")}
    )
    picked = st.selectbox("Compare training and live values of", list(drift["input"]))
    shares_chart(inputs[picked])

    st.subheader("Each live day")
    days = pd.DataFrame(report["daily"])
    st.caption(
        "Labels are known at once here. In a bank they arrive weeks later, so this part lags."
    )
    day = alt.X("day:O", title="day", axis=alt.Axis(labelAngle=0))
    left, middle, right = st.columns(3)
    with left:
        st.markdown("Transactions")
        bar_chart(
            days, day, alt.Y("rows:Q", title=None), ["day", alt.Tooltip("rows:Q", format=",")]
        )
    with middle:
        st.markdown("Fraud rate")
        bar_chart(
            days,
            day,
            alt.Y("fraud_rate:Q", title=None, axis=alt.Axis(format="%")),
            ["day", alt.Tooltip("fraud_rate:Q", format=".2%")],
        )
    with right:
        st.markdown("Share of frauds flagged")
        bar_chart(
            days,
            day,
            alt.Y(
                "flag_recall:Q",
                title=None,
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            ["day", alt.Tooltip("flag_recall:Q", format=".1%")],
        )
    with st.expander("Table"):
        st.dataframe(days, hide_index=True)

    st.subheader("Decisions")
    decisions = pd.DataFrame(report["decisions"]).T.rename_axis("decision").reset_index()
    decisions = decisions.rename(columns={"reference": "threshold rows", "live": "live rows"})
    st.caption(f"Share of rows per decision. Threshold rows: {report['reference']['scores']}.")
    st.dataframe(
        decisions,
        hide_index=True,
        column_config={
            name: st.column_config.NumberColumn(format="percent")
            for name in ("threshold rows", "live rows")
        },
    )

    comparison = bundle_json(CFG["retrain"]["demo_file"])
    if comparison is not None:
        st.subheader("Retraining")
        st.caption(
            f"A candidate trained on newer steps was compared with this model on steps "
            f"{comparison['compare_steps'][0]} to {comparison['compare_steps'][1]} "
            f"({comparison['compare_rows']:,} rows, {comparison['compare_frauds']:,} frauds), "
            f"each with its own thresholds. Rule: {comparison['rule']}."
        )
        table = pd.DataFrame(
            {
                who: {
                    "PR-AUC": comparison[who]["pr_auc"],
                    "share of frauds flagged": comparison[who].get("flag_recall"),
                    "cost (millions)": comparison[who]["cost"] / 1e6,
                }
                for who in ("current", "candidate")
            }
        )
        st.dataframe(table.round(4))
        verdict = (
            "better, promoted"
            if comparison["promoted"]
            else (
                "better, not promoted (dry run)" if comparison["candidate_better"] else "not better"
            )
        )
        st.markdown(f"Candidate: **{verdict}**")


PAGES = {
    "Score a transaction": score_page,
    "Model report": report_page,
    "Monitoring": monitoring_page,
}

st.set_page_config(page_title="UPI fraud detector")
st.title("UPI fraud detector")
st.caption(CAVEAT)
PAGES[st.sidebar.radio("Page", list(PAGES))]()
