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
    app.button[0].click().run()
    assert not app.exception
    assert metrics(app)["Decision"] == decision.upper()
    assert any(s.value == "Why" for s in app.subheader) is (decision != "allow")


def test_a_bad_id_is_explained(app: AppTest) -> None:
    app.text_input[1].set_value("bob")
    app.button[0].click().run()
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


def test_monitoring_waits_for_phase_7(app: AppTest) -> None:
    open_page(app, "Monitoring")
    assert "phase 7" in app.info[0].value


def test_app_pins_match_the_project_pins() -> None:
    project = Path("requirements.txt").read_text().splitlines()
    assert set(Path("app/requirements.txt").read_text().splitlines()) <= set(project)
