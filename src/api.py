"""The web service: check the input, call predict(), log the result."""

import json
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.load import read_config
from src.predict import current_run, predict
from src.schema import ID_PATTERN, TRANSACTION_TYPES

SETTINGS = read_config()["serving"]
MODEL_ROOT: str | None = None  # None means the configured artifacts folder
_log_lock = threading.Lock()  # requests run in threads; lines must not mix

AccountId = Annotated[str, Field(pattern=ID_PATTERN, max_length=SETTINGS["max_id_length"])]
Money = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Transaction(BaseModel):
    """Only what is known before the transaction. Any other field is rejected."""

    model_config = ConfigDict(extra="forbid", strict=True)

    step: Annotated[int, Field(ge=1, le=SETTINGS["max_step"])]
    type: Literal[tuple(TRANSACTION_TYPES)]
    amount: Money
    nameOrig: AccountId
    oldbalanceOrg: Money
    nameDest: AccountId


class Result(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    score: float
    decision: Literal["block", "review", "allow"]
    reasons: list[tuple[str, str, str]]
    model_version: str
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    current_run(MODEL_ROOT)  # load at start-up, so a missing model fails here and not later
    yield


app = FastAPI(title="UPI fraud detection (synthetic data)", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
def explain_bad_input(request: Request, error: RequestValidationError) -> JSONResponse:
    """Say which field was wrong and why."""
    errors = [
        {"field": ".".join(str(part) for part in e["loc"][1:]) or "body", "problem": e["msg"]}
        for e in error.errors()
    ]
    return JSONResponse(status_code=422, content={"errors": errors})


def _log(inputs: dict[str, Any], result: dict[str, Any]) -> None:
    line = {"time": datetime.now(timezone.utc).isoformat(), "inputs": inputs}
    line |= {k: result[k] for k in ("score", "decision", "latency_ms", "model_version")}
    path = Path(SETTINGS["log_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def _score(txn: Transaction) -> dict[str, Any]:
    inputs = txn.model_dump()
    result = predict(inputs, MODEL_ROOT)
    _log(inputs, result)
    return result


@app.post("/score")
def score(txn: Transaction) -> Result:
    return Result(**_score(txn))


@app.post("/score/batch")
def score_batch(
    txns: Annotated[list[Transaction], Field(min_length=1, max_length=SETTINGS["max_batch"])],
) -> list[Result]:
    """Each transaction is scored on its own, exactly as /score would."""
    return [Result(**_score(txn)) for txn in txns]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_version": current_run(MODEL_ROOT).run_id}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    run = current_run(MODEL_ROOT)
    return {
        "model_version": run.run_id,
        "model": run.cfg["training"]["model"],
        "thresholds": run.thresholds,
        "metrics": run.metrics,
    }
