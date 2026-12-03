import json
from pathlib import Path

import pandas as pd
import pytest

from src import registry, retrain, train


@pytest.fixture
def retrain_cfg(train_cfg: dict, tmp_path: Path) -> dict:
    """Fixture data has steps 1-100: train 1-40, val 41-50, test 51-55, then newer rows."""
    train_cfg["paths"]["artifacts"] = str(tmp_path / "models")
    train_cfg["split"] = {"train_end": 40, "val_end": 50, "test_end": 55}
    train_cfg["calibration"] = {"method": "platt", "end": 45}
    train_cfg["retrain"] = {
        "data": "sample",
        "fit": [[1, 50], [56, 65]],
        "calibrate": [66, 75],
        "thresholds": [76, 85],
        "compare": [86, 100],
        "min_gain": 0.0,
        "demo_file": "retrain.json",
    }
    train.final(train_cfg)
    return train_cfg


def test_project_windows_are_valid() -> None:
    from src.load import read_config

    retrain.check_windows(read_config())


@pytest.mark.parametrize(
    ("name", "value", "problem"),
    [
        ("fit", [[1, 52]], "test set"),
        ("compare", [54, 60], "test set"),
        ("calibrate", [67, 75], "follow"),
        ("thresholds", [77, 85], "follow"),
        ("compare", [80, 100], "after"),
        ("compare", [100, 90], "ends before"),
    ],
)
def test_bad_windows_are_refused(retrain_cfg: dict, name: str, value: list, problem: str) -> None:
    retrain_cfg["retrain"][name] = value
    with pytest.raises(ValueError, match=problem):
        retrain.check_windows(retrain_cfg)


@pytest.mark.parametrize(
    ("candidate", "won"),
    [
        ({"pr_auc": 0.62, "cost": 90.0}, True),
        ({"pr_auc": 0.62, "cost": 110.0}, False),  # better ranking, but costs more
        ({"pr_auc": 0.605, "cost": 50.0}, False),  # cheaper, but gain below min_gain
    ],
)
def test_promotion_rule(candidate: dict, won: bool) -> None:
    assert retrain.better({"pr_auc": 0.6, "cost": 100.0}, candidate, 0.01) is won


def test_candidate_never_sees_the_test_set_or_the_comparison(
    retrain_cfg: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    real = train.fit_and_pick

    def spy(cfg: dict, fit_rows: pd.DataFrame, tuned: pd.DataFrame, end: int) -> object:
        seen.extend([set(fit_rows["step"]), set(tuned["step"])])
        return real(cfg, fit_rows, tuned, end)

    monkeypatch.setattr(train, "fit_and_pick", spy)
    retrain.run(retrain_cfg, promote=False)
    used = seen[0] | seen[1]
    assert not used & set(range(51, 56))
    assert not used & set(range(86, 101))
    assert seen[0] <= set(range(1, 51)) | set(range(56, 66))
    assert seen[1] <= set(range(66, 86))


@pytest.mark.parametrize(
    ("won", "promote", "promoted"), [(True, True, True), (False, True, False), (True, False, False)]
)
def test_only_a_better_candidate_is_promoted(
    retrain_cfg: dict, monkeypatch: pytest.MonkeyPatch, won: bool, promote: bool, promoted: bool
) -> None:
    root = retrain_cfg["paths"]["artifacts"]
    before = registry.current(root)
    monkeypatch.setattr(retrain, "better", lambda *_: won)
    found = retrain.run(retrain_cfg, promote=promote)
    assert found["promoted"] is promoted
    assert registry.current(root) == (found["candidate_run"] if promoted else before)
    saved = registry.load(found["candidate_run"], root)
    assert saved.cfg["windows"]["compare"] == [86, 100]
    assert {"block", "review"} <= set(saved.thresholds)


def test_comparison_is_saved_with_both_models(retrain_cfg: dict) -> None:
    found = retrain.run(retrain_cfg, promote=False)
    folder = Path(retrain_cfg["paths"]["artifacts"]) / found["candidate_run"]
    written = json.loads((folder / "comparison.json").read_text())
    assert written["compare_steps"] == [86, 100]
    for who in ("current", "candidate"):
        assert 0 <= written[who]["pr_auc"] <= 1
        assert written[who]["pr_auc_low"] <= written[who]["pr_auc_high"]
        assert "cost" in written[who]


def test_demo_export_refuses_a_retrained_run(
    retrain_cfg: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retrain, "better", lambda *_: True)
    retrain.run(retrain_cfg)
    with pytest.raises(ValueError, match="retrained"):
        train.export_demo(retrain_cfg)


def test_comparison_can_be_copied_into_the_app_bundle(retrain_cfg: dict, tmp_path: Path) -> None:
    found = retrain.run(retrain_cfg, promote=False)
    retrain_cfg["demo"]["root"] = str(tmp_path / "demo")
    with pytest.raises(FileNotFoundError):
        retrain.copy_to_demo(retrain_cfg, found)
    (tmp_path / "demo" / found["current_run"]).mkdir(parents=True)
    path = retrain.copy_to_demo(retrain_cfg, found)
    assert json.loads(path.read_text())["candidate_run"] == found["candidate_run"]
