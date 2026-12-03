import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api, evaluate, monitor, registry, train
from src.load import load
from src.predict import builder_of


@pytest.fixture
def setup(train_cfg: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A saved model (train 1-60, calibrate 61-70, thresholds 71-80, test 81-90), the API
    serving it, and the live period 91-100."""
    root = str(tmp_path / "models")
    train_cfg["paths"]["artifacts"] = root
    train_cfg["calibration"] = {"method": "platt", "end": 70}
    train_cfg["monitor"].update(live_start=91, live_end=100, bins=5)
    run_id = train.final(train_cfg)
    log_path = tmp_path / "logs" / "p.jsonl"
    monkeypatch.setattr(api, "MODEL_ROOT", root)
    monkeypatch.setitem(api.SETTINGS, "log_path", str(log_path))
    monkeypatch.setitem(api.SETTINGS, "history_path", str(tmp_path / "logs" / "history.jsonl"))
    data = load(train_cfg["paths"]["sample"])
    return {"cfg": train_cfg, "run": registry.load(run_id, root), "data": data, "log": log_path}


def replayed(setup: dict) -> pd.DataFrame:
    """Seed the settled payments before the live period, then replay it, as main() does."""
    cfg, model = setup["cfg"], setup["run"].model
    rows = monitor.live_rows(cfg, setup["data"])
    before = monitor.settled_before(cfg, setup["data"], model, int(rows["step"].min()))
    with TestClient(api.app) as client:
        assert monitor.send_history(before, client, BATCH) == len(before)
        assert monitor.replay(rows, client, cfg["monitor"]["request_prefix"], BATCH) == len(rows)
    return rows


BATCH = 7  # small, so batches split inside a step


def test_psi_worked_example() -> None:
    value = monitor.psi(np.array([0.5, 0.5]), np.array([0.9, 0.1]), 1e-4)
    assert value == pytest.approx(0.4 * math.log(1.8) + 0.4 * math.log(5), rel=1e-9)
    assert value == pytest.approx(0.879, abs=1e-3)


def test_same_shares_give_zero() -> None:
    shares = np.array([0.1, 0.2, 0.7])
    assert monitor.psi(shares, shares, 1e-4) == 0.0


def test_an_empty_bin_stays_finite() -> None:
    value = monitor.psi(np.array([0.5, 0.5, 0.0]), np.array([0.4, 0.4, 0.2]), 1e-4)
    assert math.isfinite(value) and value > 0.25


def test_quantile_bins_hold_equal_reference_shares() -> None:
    reference = pd.Series(np.arange(1000, dtype=float))
    expected, actual, names = monitor.bin_shares(reference, reference + 0.25, 10)
    assert len(names) == 10
    np.testing.assert_allclose(expected, 0.1)
    assert actual.sum() == pytest.approx(1.0)


def test_repeated_values_merge_bins() -> None:
    reference = pd.Series([1.0] * 900 + list(np.linspace(0, 0.9, 100)))
    expected, actual, names = monitor.bin_shares(reference, reference, 10)
    assert len(names) < 10
    assert expected.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(expected, actual)


def test_categories_get_one_bin_each_including_new_ones() -> None:
    reference = pd.Series(["TRANSFER"] * 3 + ["CASH_OUT"])
    live = pd.Series(["TRANSFER", "PAYMENT"])
    expected, actual, names = monitor.bin_shares(reference, live, 10)
    assert names == ["CASH_OUT", "PAYMENT", "TRANSFER"]
    np.testing.assert_allclose(expected, [0.25, 0.0, 0.75])
    np.testing.assert_allclose(actual, [0.0, 0.5, 0.5])


def test_status_uses_the_configured_limits() -> None:
    limits = {"psi_warn": 0.1, "psi_alert": 0.25}
    assert [monitor.status(v, limits) for v in (0.05, 0.1, 0.25)] == ["stable", "watch", "alert"]


def test_live_rows_are_the_live_window_in_time_order(setup: dict) -> None:
    rows = monitor.live_rows(setup["cfg"], setup["data"])
    assert rows["step"].between(91, 100).all()
    assert rows["step"].is_monotonic_increasing
    assert len(rows) == setup["data"]["step"].between(91, 100).sum()


def test_live_window_may_not_reach_the_test_set(setup: dict) -> None:
    setup["cfg"]["monitor"]["live_start"] = 85
    with pytest.raises(ValueError, match="after the test set"):
        monitor.live_rows(setup["cfg"], setup["data"])


def test_rebuilt_scores_equal_the_service_with_settled_history(setup: dict) -> None:
    rows = replayed(setup)
    logged = monitor.read_log(setup["log"], setup["cfg"]["monitor"]["request_prefix"])
    assert list(logged.index) == list(rows.index)
    model = setup["run"].model
    before = monitor.settled_before(setup["cfg"], setup["data"], model, 91)
    served = monitor.served_scores(model, before, rows)
    np.testing.assert_allclose(logged["score"].to_numpy(), served, rtol=1e-12)


def test_report_covers_every_replayed_row(setup: dict) -> None:
    rows = replayed(setup)
    cfg = setup["cfg"]
    logged = monitor.read_log(setup["log"], cfg["monitor"]["request_prefix"])
    report = monitor.build_report(cfg, setup["run"], setup["data"], logged)
    assert report["live_rows"] == len(rows)
    assert report["live_frauds"] == int(rows["isFraud"].sum())
    assert sum(day["rows"] for day in report["daily"]) == len(rows)
    assert set(report["features"]) >= {"amount", "type", "payee_received_count"}
    for found in [*report["features"].values(), report["score"]]:
        assert found["psi"] >= 0 and found["status"] in ("stable", "watch", "alert")
        assert sum(found["live_share"]) == pytest.approx(1.0, abs=1e-3)
    shares = [report["decisions"][kind]["live"] for kind in ("block", "review", "allow")]
    assert sum(shares) == pytest.approx(1.0)
    assert report["retrain_recommended"] == bool(report["alerts"])


def test_report_files_are_written(setup: dict, tmp_path: Path) -> None:
    replayed(setup)
    cfg = setup["cfg"]
    logged = monitor.read_log(setup["log"], cfg["monitor"]["request_prefix"])
    report = monitor.build_report(cfg, setup["run"], setup["data"], logged)
    folder = monitor.write_report(report, tmp_path / "out")
    assert json.loads((folder / "report.json").read_text())["run_id"] == setup["run"].run_id
    assert "| payee_received_count |" in (folder / "report.md").read_text()


def test_log_keeps_the_latest_line_and_only_replayed_ones(tmp_path: Path) -> None:
    inputs = {"step": 95, "type": "TRANSFER", "amount": 1.0, "nameOrig": "C1",
              "oldbalanceOrg": 2.0, "nameDest": "C2"}  # fmt: skip
    line = {"inputs": inputs, "decision": "allow", "model_version": "m", "latency_ms": 1.0}
    path = tmp_path / "p.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({**line, "request_id": rid, "score": score})
            for rid, score in [("live-7", 0.1), ("other", 0.5), ("live-7", 0.2)]
        )
    )
    logged = monitor.read_log(path, "live-")
    assert list(logged.index) == [7] and logged.loc[7, "score"] == 0.2


def test_a_log_from_another_model_is_refused(setup: dict) -> None:
    replayed(setup)
    cfg = setup["cfg"]
    logged = monitor.read_log(setup["log"], cfg["monitor"]["request_prefix"])
    logged.loc[logged.index[0], "model_version"] = "someone-else"
    with pytest.raises(ValueError, match="model versions"):
        monitor.build_report(cfg, setup["run"], setup["data"], logged)


def test_a_rejected_row_stops_the_replay(setup: dict) -> None:
    rows = monitor.live_rows(setup["cfg"], setup["data"]).head(2).copy()
    rows.loc[rows.index[1], "amount"] = -1.0
    with TestClient(api.app) as client, pytest.raises(RuntimeError, match="422"):
        monitor.replay(rows, client, "live-", BATCH)


def test_reference_follows_a_retrained_runs_own_windows(setup: dict) -> None:
    windows = {"fit": [[1, 50], [56, 65]], "calibrate": [66, 75], "thresholds": [76, 85]}
    found = monitor.reference_rows({**setup["run"].cfg, "windows": windows}, setup["data"])
    assert set(found["train"]["step"]) <= set(range(1, 51)) | set(range(56, 66))
    assert found["tuned"]["step"].between(66, 85).all()
    assert found["calibration_end"] == 75
    assert found["features_text"] == "training rows, steps 1-50, 56-65"


def test_reference_of_a_final_run_uses_the_split(setup: dict) -> None:
    found = monitor.reference_rows(setup["run"].cfg, setup["data"])
    assert found["train"]["step"].max() <= 60
    assert found["tuned"]["step"].between(61, 80).all()
    assert found["calibration_end"] == 70


def test_settled_history_skips_the_test_set_and_known_steps(setup: dict) -> None:
    before = monitor.settled_before(setup["cfg"], setup["data"], setup["run"].model, 91)
    assert before["step"].between(61, 80).all()  # model history ends at 60; test is 81-90
    assert len(before) == setup["data"]["step"].between(61, 80).sum()


def test_settled_rows_are_removed_after_use(setup: dict) -> None:
    model = setup["run"].model
    before = monitor.settled_before(setup["cfg"], setup["data"], model, 91)
    rows = monitor.live_rows(setup["cfg"], setup["data"])
    frozen = evaluate.fraud_scores(model, rows)
    with monitor.settled(model, before):
        assert not np.array_equal(evaluate.fraud_scores(model, rows), frozen)
    np.testing.assert_array_equal(evaluate.fraud_scores(model, rows), frozen)
    assert not hasattr(builder_of(model), "added_")


def test_history_changes_the_scores_of_later_steps(setup: dict) -> None:
    """Without settled history the payee counts stop at the model's training data."""
    rows = replayed(setup)
    logged = monitor.read_log(setup["log"], setup["cfg"]["monitor"]["request_prefix"])
    frozen = monitor.served_scores(setup["run"].model, setup["data"].iloc[:0], rows)
    assert not np.allclose(logged["score"].to_numpy(), frozen)
