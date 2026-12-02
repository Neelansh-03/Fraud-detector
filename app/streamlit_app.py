"""The demo UI. It shows what predict() and the exported files say; it computes no scores."""

import json
import re
import sys
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

# Streamlit puts app/ on the import path; src/ sits one level up.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.load import read_config  # noqa: E402
from src.predict import current_run, predict  # noqa: E402
from src.schema import ID_PATTERN, TRANSACTION_TYPES  # noqa: E402

CFG = read_config()
ROOT = CFG["demo"]["root"]
LINE = "#2a78d6"
CAVEAT = "Synthetic PaySim mobile-money data, not real UPI data."


def bundle_file(name: str) -> Path:
    return Path(ROOT) / current_run(ROOT).run_id / name


@st.cache_data
def examples() -> list[dict[str, Any]]:
    return json.loads(bundle_file("examples.json").read_text(encoding="utf-8"))


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(bundle_file(name))


def example_name(number: int) -> str:
    txn, fraud = examples()[number]["txn"], examples()[number]["isFraud"]
    kind = "fraud" if fraud else "normal"
    return f"{number + 1}. {txn['type']} of {txn['amount']:,.2f} (really {kind})"


def cutoff_name(value: float) -> str:
    return "nobody" if value == float("inf") else f"{value:.6f}"


def score_page() -> None:
    st.header("Score a transaction")
    number = st.selectbox("Start from an example", range(len(examples())), format_func=example_name)
    example = examples()[number]
    start = example["txn"]
    # Keys change with the example, so the form refills.
    with st.form(f"form{number}"):
        left, right = st.columns(2)
        kind = left.selectbox(
            "Type", TRANSACTION_TYPES, TRANSACTION_TYPES.index(start["type"]), key=f"type{number}"
        )
        amount = right.number_input(
            "Amount", min_value=0.0, value=start["amount"], key=f"amount{number}"
        )
        balance = left.number_input(
            "Sender balance before", min_value=0.0, value=start["oldbalanceOrg"], key=f"bal{number}"
        )
        step = right.number_input(
            "Step (hour number)", 1, CFG["serving"]["max_step"], start["step"], key=f"step{number}"
        )
        sender = left.text_input("Sender id", start["nameOrig"], key=f"sender{number}")
        payee = right.text_input("Payee id", start["nameDest"], key=f"payee{number}")
        pressed = st.form_submit_button("Score")
    st.caption("A payee that is not in an example has no history here, so it counts as new.")
    if not pressed:
        return

    bad = [n for n, v in [("Sender id", sender), ("Payee id", payee)] if not re.fullmatch(ID_PATTERN, v)]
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
        st.write("What really happened:", "**fraud**" if example["isFraud"] else "**normal**")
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
    st.caption("The starting cut-offs also obey limits on how many rows may be blocked and reviewed.")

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


def monitoring_page() -> None:
    st.header("Monitoring")
    st.info("The drift report is built in phase 7. There is nothing to show yet.")


PAGES = {
    "Score a transaction": score_page,
    "Model report": report_page,
    "Monitoring": monitoring_page,
}

st.set_page_config(page_title="Fraud detection demo")
st.title("UPI-style fraud detection demo")
st.caption(CAVEAT)
PAGES[st.sidebar.radio("Page", list(PAGES))]()
