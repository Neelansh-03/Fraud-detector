"""The only place that reads or writes trained model files."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import yaml

from src.load import read_config


@dataclass
class SavedRun:
    run_id: str
    model: Any
    cfg: dict[str, Any]
    metrics: dict[str, float]
    thresholds: dict[str, float]


def _root(root: str | Path | None) -> Path:
    return Path(root if root is not None else read_config()["paths"]["artifacts"])


def save(
    run_id: str,
    model: Any,
    cfg: dict[str, Any],
    metrics: dict[str, float],
    thresholds: dict[str, float],
    root: str | Path | None = None,
) -> Path:
    """Write one run's files to artifacts/<run_id>/."""
    folder = _root(root) / run_id
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, folder / "model.joblib", compress=3)
    (folder / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (folder / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    return folder


def load(run_id: str, root: str | Path | None = None) -> SavedRun:
    """Read one saved run. Only load runs this project wrote: joblib files can run code."""
    folder = _root(root) / run_id
    return SavedRun(
        run_id=run_id,
        model=joblib.load(folder / "model.joblib"),
        cfg=yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")),
        metrics=json.loads((folder / "metrics.json").read_text(encoding="utf-8")),
        thresholds=json.loads((folder / "thresholds.json").read_text(encoding="utf-8")),
    )


def stamp(run_id: str, root: str | Path | None = None) -> tuple[int, int]:
    """When the model file was last written, and its size. Both change when the file is replaced."""
    info = (_root(root) / run_id / "model.joblib").stat()
    return info.st_mtime_ns, info.st_size


def set_current(run_id: str, root: str | Path | None = None) -> None:
    if not (_root(root) / run_id / "model.joblib").exists():
        raise FileNotFoundError(f"No saved model for run {run_id}")
    (_root(root) / "current.txt").write_text(run_id, encoding="utf-8")


def current(root: str | Path | None = None) -> str:
    """Return the run_id in use."""
    return (_root(root) / "current.txt").read_text(encoding="utf-8").strip()
