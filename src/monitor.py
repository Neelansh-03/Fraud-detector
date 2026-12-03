"""Watch the served model from outside: replay live traffic through the API, then measure drift.

Replay sends each live row to POST /score with the request id <prefix><row number>, so the
prediction log can be joined back to the labels. The report compares live inputs and scores with
the ones the model was trained and tuned on (PSI), and shows labelled results per day.

Use: python -m src.monitor [--limit N] [--skip-replay] [--demo]
"""

import argparse
import copy
import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import evaluate, registry
from src.load import load, read_config
from src.log import get_logger
from src.predict import INPUT_FIELDS, builder_of, decide
from src.split import in_ranges

REQUEST_ID_HEADER = "X-Request-ID"
ADDED = ("added_", "added_keys_")  # what add_history stores in a feature builder
KEPT = ["score", "decision", "model_version", "latency_ms"]  # log fields the report reads
logger = get_logger(__name__)


# ---------- the data ----------


def data_path(cfg: dict[str, Any], which: str) -> str:
    return cfg["paths"][{"sample": "sample", "full": "parquet"}[which]]


def live_rows(cfg: dict[str, Any], data: pd.DataFrame) -> pd.DataFrame:
    """The live period: after the test set, up to monitor.live_end, in time order."""
    settings = cfg["monitor"]
    if settings["live_start"] <= cfg["split"]["test_end"]:
        raise ValueError("The live period must start after the test set")
    inside = data["step"].between(settings["live_start"], settings["live_end"])
    return data[inside].sort_values("step", kind="stable")


def reference_rows(run_cfg: dict[str, Any], data: pd.DataFrame) -> dict[str, Any]:
    """What the run learned from: its training rows, and its threshold rows with the calibration
    rows before them (scored together, so payee history has no gap). A retrained run names its
    own windows; a run from train.final uses the split."""
    step, windows = data["step"], run_cfg.get("windows")
    if windows:
        fit, tuned = windows["fit"], [windows["calibrate"][0], windows["thresholds"][1]]
        end = windows["calibrate"][1]
    else:
        split = run_cfg["split"]
        fit, tuned, end = (
            [[1, split["train_end"]]],
            [split["train_end"] + 1, split["val_end"]],
            (run_cfg["calibration"]["end"]),
        )
    return {
        "train": data[in_ranges(step, fit)],
        "tuned": data[step.between(*tuned)],
        "calibration_end": end,
        "features_text": "training rows, steps " + ", ".join(f"{a}-{b}" for a, b in fit),
        "scores_text": f"threshold rows, steps {end + 1}-{tuned[1]}",
    }


# ---------- replay ----------


def as_request(row: pd.Series) -> dict[str, Any]:
    """One row as the JSON the API expects: plain Python numbers and strings."""
    return {
        name: row[name].item() if hasattr(row[name], "item") else row[name] for name in INPUT_FIELDS
    }


def send_history(rows: pd.DataFrame, client: httpx.Client, batch: int) -> int:
    """Report rows as settled payments (POST /history); return how many the API had not seen."""
    added = 0
    for start in range(0, len(rows), batch):
        part = [as_request(row) for _, row in rows.iloc[start : start + batch].iterrows()]
        answer = client.post("/history", json=part)
        if answer.status_code != 200:
            raise RuntimeError(f"History failed with {answer.status_code}: {answer.text}")
        added += answer.json()["added"]
    return added


def replay(
    rows: pd.DataFrame, client: httpx.Client, prefix: str, batch: int, every: int = 1000
) -> int:
    """Step by step: score each row (POST /score), then report the step's rows as settled, as
    a payment system would. Rows of one step never see each other, so the order inside a step
    does not matter. Returns how many were scored; stops at the first failure."""
    done = 0
    for _, group in rows.groupby("step", sort=True):
        for number, row in group.iterrows():
            answer = client.post(
                "/score", json=as_request(row), headers={REQUEST_ID_HEADER: f"{prefix}{number}"}
            )
            if answer.status_code != 200:
                raise RuntimeError(f"Row {number} failed with {answer.status_code}: {answer.text}")
            done += 1
            if done % every == 0:
                logger.info("replay_progress", sent=done, of=len(rows))
        send_history(group, client, batch)
    logger.info("replay_finished", sent=done)
    return done


def read_log(path: str | Path, prefix: str) -> pd.DataFrame:
    """Replayed lines of the prediction log, one per row number (the latest if sent twice)."""
    lines = []
    with open(path, encoding="utf-8") as file:
        for text in file:
            line = json.loads(text)
            if line["request_id"].startswith(prefix):
                row = int(line["request_id"].removeprefix(prefix))
                lines.append({"row": row, **line["inputs"], **{k: line[k] for k in KEPT}})
    if not lines:
        raise ValueError(f"No lines with request ids starting {prefix!r} in {path}")
    return pd.DataFrame(lines).drop_duplicates("row", keep="last").set_index("row")


# ---------- features and scores as served ----------


def settled_before(
    cfg: dict[str, Any], data: pd.DataFrame, model: Any, first_step: int
) -> pd.DataFrame:
    """Payments the ledger would have reported before first_step: everything after the model's
    own history. Test steps are left out, because the test set stays unread."""
    step, split = data["step"], cfg["split"]
    test = step.between(split["val_end"] + 1, split["test_end"])
    return data[(step > builder_of(model).history_end_) & (step < first_step) & ~test]


@contextmanager
def settled(model: Any, rows: pd.DataFrame) -> Iterator[Any]:
    """The model with rows added to its payee history, only inside the with block, so a model
    file is never saved with them."""
    builder = builder_of(model)
    before = {name: copy.deepcopy(getattr(builder, name, None)) for name in ADDED}
    builder.add_history(rows)
    try:
        yield model
    finally:
        for name, value in before.items():
            if value is None:
                builder.__dict__.pop(name, None)
            else:
                setattr(builder, name, value)


def served_features(model: Any, settled_rows: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Features as the service built them: history is the model's own plus settled_rows, and
    each live row sees the live rows of earlier steps (reported after scoring). rows must be one
    continuous period starting where settled_rows end."""
    with settled(model, settled_rows):
        return builder_of(model).transform(rows)


def served_scores(model: Any, settled_rows: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Scores as the service gives them (see served_features), in the order of rows."""
    with settled(model, settled_rows):
        return evaluate.fraud_scores(model, rows)


# ---------- drift ----------


def bin_shares(
    reference: pd.Series, values: pd.Series, bins: int
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Share of reference and of values in each bin, and the bin names.

    Numbers with more distinct values than bins: bins hold equal shares of the reference.
    Repeated values make equal cut points; those are merged. Anything else (types, yes/no
    flags, small counts): one bin per value seen in either.
    """
    numeric = pd.api.types.is_numeric_dtype(reference)
    if numeric and reference.nunique() > bins:
        inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
        ref_bin = np.searchsorted(inner, reference, side="right")
        val_bin = np.searchsorted(inner, values, side="right")
        size = len(inner) + 1
        edges = [-np.inf, *inner, np.inf]
        names = [f"[{edges[i]:.4g}, {edges[i + 1]:.4g})" for i in range(size)]
        ref_share = np.bincount(ref_bin, minlength=size) / len(reference)
        val_share = np.bincount(val_bin, minlength=size) / len(values)
        return ref_share, val_share, names
    kinds = sorted(set(reference.unique()) | set(values.unique()), key=str)
    ref_share = reference.value_counts(normalize=True).reindex(kinds, fill_value=0).to_numpy()
    val_share = values.value_counts(normalize=True).reindex(kinds, fill_value=0).to_numpy()
    return ref_share, val_share, [str(kind) for kind in kinds]


def psi(expected: np.ndarray, actual: np.ndarray, floor: float) -> float:
    """Population stability index: sum of (actual - expected) * ln(actual / expected).

    Worked example: expected [0.5, 0.5], actual [0.9, 0.1]
    -> 0.4 * ln(1.8) + (-0.4) * ln(0.2) = 0.235 + 0.644 = 0.879.
    Shares below floor are raised to it, so an empty bin cannot make it infinite.
    """
    e, a = np.maximum(expected, floor), np.maximum(actual, floor)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float, settings: dict[str, Any]) -> str:
    if value >= settings["psi_alert"]:
        return "alert"
    return "watch" if value >= settings["psi_warn"] else "stable"


def drift_table(reference: pd.DataFrame, live: pd.DataFrame, settings: dict[str, Any]) -> dict:
    """PSI and status per column, with the bin shares behind it."""
    table = {}
    for name in reference.columns:
        expected, actual, names = bin_shares(reference[name], live[name], settings["bins"])
        value = psi(expected, actual, settings["psi_floor"])
        table[name] = {
            "psi": round(value, 4),
            "status": status(value, settings),
            "bins": names,
            "reference_share": np.round(expected, 5).tolist(),
            "live_share": np.round(actual, 5).tolist(),
        }
    return table


# ---------- labelled results ----------


def daily(
    rows: pd.DataFrame, thresholds: dict[str, float], cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Per live day: volume, fraud rate and what the served decisions caught.

    rows needs step, amount, type, isFraud and score. Here labels exist at once; in a bank they
    arrive weeks later (chargebacks), so this part of the report always lags.
    """
    hours = cfg["features"]["hours_per_day"]
    result = []
    for day, group in rows.groupby((rows["step"] - 1) // hours):
        y, scores = group["isFraud"], group["score"].to_numpy()
        found = evaluate.decision_metrics(
            y, scores, group["amount"], group["type"], thresholds, cfg["costs"]
        )
        both = 0 < y.sum() < len(y)
        result.append(
            {
                "day": int(day),
                "rows": len(group),
                "frauds": int(y.sum()),
                "fraud_rate": float(y.mean()),
                "pr_auc": float(average_precision_score(y, scores)) if both else None,
                "flag_recall": found.get("flag_recall"),
                "flag_precision": found.get("flag_precision"),
                "cost": found["cost"],
                "cost_allow_all": found["cost_allow_all"],
            }
        )
    return result


# ---------- the report ----------


def build_report(
    cfg: dict[str, Any], run: registry.SavedRun, data: pd.DataFrame, logged: pd.DataFrame
) -> dict:
    """Drift and labelled results of the replayed rows against what the run learned from."""
    settings = cfg["monitor"]
    versions = logged["model_version"].unique()
    if list(versions) != [run.run_id]:
        raise ValueError(f"Log has model versions {list(versions)}, expected {run.run_id}")
    live = data.loc[logged.index].assign(score=logged["score"], decision=logged["decision"])
    if (live["step"] <= cfg["split"]["test_end"]).any():
        raise ValueError("Replayed rows include the test set or earlier steps")

    found = reference_rows(run.cfg, data)
    train, tuned = found["train"], found["tuned"]
    reference_features = builder_of(run.model).transform(train)
    late = (tuned["step"] > found["calibration_end"]).to_numpy()
    reference_scores = evaluate.fraud_scores(run.model, tuned)[late]
    first = int(live["step"].min())
    before = settled_before(cfg, data, run.model, first)
    live_features = served_features(run.model, before, live.sort_values("step", kind="stable"))

    features = drift_table(reference_features, live_features, settings)
    score = drift_table(pd.DataFrame({"score": reference_scores}), live[["score"]], settings)[
        "score"
    ]
    reference_decisions = pd.Series([decide(s, run.thresholds) for s in reference_scores])
    shift = {
        kind: {
            "reference": float((reference_decisions == kind).mean()),
            "live": float((live["decision"] == kind).mean()),
        }
        for kind in ("block", "review", "allow")
    }
    alerts = [
        name for name, found in {**features, "score": score}.items() if found["status"] == "alert"
    ]
    return {
        "run_id": run.run_id,
        "live_steps": [int(live["step"].min()), int(live["step"].max())],
        "live_rows": len(live),
        "live_frauds": int(live["isFraud"].sum()),
        "reference": {
            "features": found["features_text"],
            "scores": found["scores_text"],
            "rows": len(train),
            "fraud_rate": float(train["isFraud"].mean()),
        },
        "history": {
            "model_history_ends": builder_of(run.model).history_end_,
            "settled_before_live": len(before),
            "missing_steps": [cfg["split"]["val_end"] + 1, cfg["split"]["test_end"]],
        },
        "latency_ms_p50": float(logged["latency_ms"].quantile(0.5)),
        "latency_ms_p95": float(logged["latency_ms"].quantile(0.95)),
        "features": features,
        "score": score,
        "decisions": shift,
        "daily": daily(live, run.thresholds, cfg),
        "alerts": alerts,
        "retrain_recommended": bool(alerts),
        "thresholds": {"warn": settings["psi_warn"], "alert": settings["psi_alert"]},
    }


def markdown(report: dict[str, Any]) -> str:
    """The same report, readable."""
    lines = [
        f"# Drift report for run {report['run_id']}",
        "",
        (
            f"Live steps {report['live_steps'][0]}-{report['live_steps'][1]}: "
            f"{report['live_rows']:,} rows, {report['live_frauds']:,} frauds. "
            f"Reference: {report['reference']['features']} "
            f"(fraud rate {report['reference']['fraud_rate']:.3%})."
        ),
        "",
        (
            f"Payee history: the model's own up to step {report['history']['model_history_ends']}"
            f", then {report['history']['settled_before_live']:,} settled payments before the live"
            " period and each live step after it is scored. Test steps"
            f" {report['history']['missing_steps'][0]}-{report['history']['missing_steps'][1]}"
            " stay unread, so payee counts just after them are slightly low."
        ),
        "",
        f"Retraining recommended: **{'yes' if report['retrain_recommended'] else 'no'}**"
        + (f" (alerts: {', '.join(report['alerts'])})" if report["alerts"] else ""),
        "",
        "| Input | PSI | Status |",
        "|---|---|---|",
    ]
    for name, found in {**report["features"], "score": report["score"]}.items():
        lines.append(f"| {name} | {found['psi']:.3f} | {found['status']} |")
    lines += [
        "",
        "| Day | Rows | Fraud rate | PR-AUC | Share of frauds flagged |",
        "|---|---|---|---|---|",
    ]
    for day in report["daily"]:
        pr_auc = "-" if day["pr_auc"] is None else f"{day['pr_auc']:.3f}"
        recall = "-" if day["flag_recall"] is None else f"{day['flag_recall']:.1%}"
        lines.append(
            f"| {day['day']} | {day['rows']:,} | {day['fraud_rate']:.2%} | {pr_auc} | {recall} |"
        )
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (folder / "report.md").write_text(markdown(report), encoding="utf-8")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="replay only the first N live rows")
    parser.add_argument("--skip-replay", action="store_true", help="report on the existing log")
    parser.add_argument("--demo", action="store_true", help="copy the report into the app bundle")
    options = parser.parse_args()
    cfg = read_config()
    settings = cfg["monitor"]
    data = load(data_path(cfg, settings["data"]))
    if not options.skip_replay:
        rows = live_rows(cfg, data)
        rows = rows.head(options.limit) if options.limit else rows
        batch = cfg["serving"]["max_batch"]
        with httpx.Client(
            base_url=settings["api_url"], timeout=settings["timeout_seconds"]
        ) as client:
            served = registry.load(
                client.get("/health").json()["model_version"], cfg["paths"]["artifacts"]
            )
            first = int(rows["step"].min())
            seeded = send_history(settled_before(cfg, data, served.model, first), client, batch)
            logger.info("history_seeded", rows=seeded, before_step=first)
            replay(rows, client, settings["request_prefix"], batch)
    logged = read_log(cfg["serving"]["log_path"], settings["request_prefix"])
    artifacts = cfg["paths"]["artifacts"]
    run = registry.load(logged["model_version"].iloc[-1], artifacts)
    report = build_report(cfg, run, data, logged)
    folder = write_report(report, Path(artifacts) / run.run_id / settings["report_dir"])
    print(markdown(report))
    print("wrote", folder)
    if options.demo:
        target = Path(cfg["demo"]["root"]) / run.run_id
        if not target.exists():
            raise FileNotFoundError(f"No app bundle for run {run.run_id} in {target.parent}")
        shutil.copyfile(folder / "report.json", target / settings["demo_file"])
        print("copied to", target / settings["demo_file"])


if __name__ == "__main__":
    main()
