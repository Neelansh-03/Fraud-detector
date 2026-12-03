"""The app against the committed demo bundle."""

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import predict, registry
from src.load import read_config

ROOT = read_config()["demo"]["root"]


@pytest.fixture
def app() -> AppTest:
    return AppTest.from_file(str(Path("app/streamlit_app.py").resolve()), default_timeout=60).run()


def open_page(app: AppTest, name: str) -> AppTest:
    return app.sidebar.radio[0].set_value(name).run()


def bundle(name: str) -> Path:
    return Path(ROOT) / registry.current(ROOT) / name


def metrics(app: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in app.metric}


def test_every_committed_example_scores_as_exported() -> None:
    for example in json.loads(bundle("examples.json").read_text()):
        found = predict.predict(example["txn"], ROOT)
        assert found["score"] == pytest.approx(example["score"], abs=1e-9)
        assert found["decision"] == example["decision"]


def test_examples_are_validation_rows() -> None:
    cfg = read_config()
    for example in json.loads(bundle("examples.json").read_text()):
        assert cfg["calibration"]["end"] < example["txn"]["step"] <= cfg["split"]["val_end"]


@pytest.mark.parametrize("decision", ["block", "review", "allow"])
def test_scoring_an_example_shows_its_decision(app: AppTest, decision: str) -> None:
    found = json.loads(bundle("examples.json").read_text())
    number = next(i for i, e in enumerate(found) if e["decision"] == decision)
    app.selectbox[0].set_value(number).run()
    app.button[1].click().run()
    assert not app.exception
    assert metrics(app)["Decision"] == decision.upper()
    assert any(s.value == "Why" for s in app.subheader) is (decision != "allow")


def test_a_bad_id_is_explained(app: AppTest) -> None:
    app.text_input[1].set_value("bob")
    app.button[1].click().run()
    assert "Payee id" in app.error[0].value
    assert not app.metric


def test_report_starts_at_the_chosen_thresholds(app: AppTest) -> None:
    open_page(app, "Model report")
    assert not app.exception
    saved = registry.load(registry.current(ROOT), ROOT).metrics
    assert metrics(app)["Cost (millions)"] == f"{saved['cost'] / 1e6:,.1f}"
    assert metrics(app)["Frauds caught"] == f"{saved['flag_recall']:.1%}"


def test_report_explains_a_review_cutoff_above_block(app: AppTest) -> None:
    open_page(app, "Model report")
    app.select_slider[1].set_value(float("inf")).run()
    assert "review cut-off" in app.error[0].value


def test_lower_review_cutoff_catches_more(app: AppTest) -> None:
    open_page(app, "Model report")
    before = float(metrics(app)["Frauds caught"].rstrip("%"))
    app.select_slider[1].set_value(lowest_cutoff()).run()
    assert not app.exception
    assert float(metrics(app)["Frauds caught"].rstrip("%")) > before


def lowest_cutoff() -> float:
    return float(pd.read_csv(bundle("cutoffs.csv"))["review"].min())


def test_monitoring_shows_the_committed_drift_report(app: AppTest) -> None:
    report = json.loads(bundle(read_config()["monitor"]["demo_file"]).read_text())
    open_page(app, "Monitoring")
    assert not app.exception
    assert metrics(app)["Live transactions"] == f"{report['live_rows']:,}"
    shown = app.dataframe[0].value
    assert set(shown["input"]) == {*report["features"], "score"}
    assert shown["PSI"].is_monotonic_decreasing


def test_monitoring_compares_any_chosen_input(app: AppTest) -> None:
    open_page(app, "Monitoring")
    for name in app.selectbox[0].options:
        app.selectbox[0].set_value(name).run()
        assert not app.exception


def test_app_pins_match_the_project_pins() -> None:
    project = Path("requirements.txt").read_text().splitlines()
    assert set(Path("app/requirements.txt").read_text().splitlines()) <= set(project)


def pool() -> pd.DataFrame:
    return pd.read_parquet(bundle(read_config()["demo"]["pool_file"]))


def test_pool_rows_score_as_exported() -> None:
    for txn in pool().sample(200, random_state=0).to_dict("records"):
        found = predict.predict(txn, ROOT)
        assert found["score"] == pytest.approx(txn["score"], abs=1e-9)
        assert found["decision"] == txn["decision"]


def test_pool_holds_only_threshold_rows() -> None:
    cfg = read_config()
    assert pool()["step"].between(cfg["calibration"]["end"] + 1, cfg["split"]["val_end"]).all()


def test_the_page_says_how_to_score_your_own(app: AppTest) -> None:
    assert any("try your own transaction" in c.value for c in app.caption)
    assert app.selectbox[0].label == "Start from an example (optional)"


@pytest.mark.parametrize(("kind", "check"), [("Fraud only", "fraud"), ("Flagged only", "flagged")])
def test_random_draws_follow_the_choice(app: AppTest, kind: str, check: str) -> None:
    rows = pool().set_index(["nameOrig", "nameDest", "step"])
    for _ in range(5):
        app.radio[0].set_value(kind)
        app.button[0].click().run()
        txn = app.session_state["drawn"]["txn"]
        row = rows.loc[(txn["nameOrig"], txn["nameDest"], txn["step"])]
        assert row["isFraud"] == 1 if check == "fraud" else row["decision"] != "allow"


def test_a_drawn_transaction_fills_the_form_and_scores(app: AppTest) -> None:
    app.radio[0].set_value("Flagged only")
    app.button[0].click().run()
    txn = app.session_state["drawn"]["txn"]
    assert app.text_input[1].value == txn["nameDest"]
    app.button[1].click().run()
    assert not app.exception
    assert metrics(app)["Decision"] in {"BLOCK", "REVIEW"}
    assert any("What really happened" in str(m.value) for m in app.markdown)


def test_choosing_an_example_clears_the_draw(app: AppTest) -> None:
    app.button[0].click().run()
    app.selectbox[0].set_value(3).run()
    assert "drawn" not in app.session_state
    assert (
        app.text_input[1].value
        == json.loads(bundle("examples.json").read_text())[3]["txn"]["nameDest"]
    )
