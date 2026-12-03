"""The web service: check the input, call predict(), log the result."""

import json
import os
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from src import predict as serving
from src.load import read_config
from src.log import get_logger
from src.predict import current_run, predict, remember
from src.schema import ID_PATTERN, TRANSACTION_TYPES

SETTINGS = read_config()["serving"]
MODEL_ROOT_VARIABLE = "FRAUD_MODEL_ROOT"  # lets a container choose the model folder
HISTORY_VARIABLE = "FRAUD_HISTORY_PATH"  # set but empty: history off (a public, read-only API)
REQUEST_ID_HEADER = "X-Request-ID"
SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")  # anything else is replaced, not logged
_log_lock = threading.Lock()  # requests run in threads; lines must not mix
logger = get_logger(__name__)


def model_root() -> str | None:
    """The environment variable if set, else serving.model_root; None means paths.artifacts."""
    return os.environ.get(MODEL_ROOT_VARIABLE) or SETTINGS["model_root"]


MODEL_ROOT = model_root()


def history_path() -> str | None:
    """The environment variable if set (empty means off), else serving.history_path."""
    if HISTORY_VARIABLE in os.environ:
        return os.environ[HISTORY_VARIABLE] or None
    return SETTINGS["history_path"]


def history_enabled() -> bool:
    return HISTORY_VARIABLE not in os.environ or bool(os.environ[HISTORY_VARIABLE])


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
    serving.HISTORY_PATH = history_path()  # the app never sets it, so it stays stateless
    run = current_run(MODEL_ROOT)  # load at start-up, so a missing model fails here, not later
    logger.info("api_started", model_version=run.run_id, model_root=MODEL_ROOT)
    yield


app = FastAPI(title="UPI fraud detection (synthetic data)", lifespan=lifespan)


@app.middleware("http")
async def trace_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give each request an id, log one line for it, and turn crashes into a short JSON error."""
    given = request.headers.get(REQUEST_ID_HEADER, "")
    request_id = given if SAFE_REQUEST_ID.fullmatch(given) else uuid.uuid4().hex
    request.state.request_id = request_id
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # The traceback goes to the log only; the caller learns nothing about the inside.
        logger.exception("request_failed", request_id=request_id, path=request.url.path)
        content = {"errors": [{"field": "server", "problem": "internal error"}]}
        response = JSONResponse(status_code=500, content={**content, "request_id": request_id})
    response.headers[REQUEST_ID_HEADER] = request_id
    logger.info(
        "request",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return response


@app.exception_handler(RequestValidationError)
def explain_bad_input(request: Request, error: RequestValidationError) -> JSONResponse:
    """Say which field was wrong and why."""
    errors = [
        {"field": ".".join(str(part) for part in e["loc"][1:]) or "body", "problem": e["msg"]}
        for e in error.errors()
    ]
    return JSONResponse(status_code=422, content={"errors": errors})


def _log(inputs: dict[str, Any], result: dict[str, Any], request_id: str) -> None:
    """One line per scored transaction: the data the monitoring step reads later."""
    line = {"time": datetime.now(UTC).isoformat(), "request_id": request_id, "inputs": inputs}
    line |= {k: result[k] for k in ("score", "decision", "latency_ms", "model_version")}
    path = Path(SETTINGS["log_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def _score(txn: Transaction, request: Request) -> dict[str, Any]:
    inputs = txn.model_dump()
    result = predict(inputs, MODEL_ROOT)
    _log(inputs, result, request.state.request_id)
    return result


@app.post("/score")
def score(txn: Transaction, request: Request) -> Result:
    return Result(**_score(txn, request))


@app.post("/score/batch")
def score_batch(
    txns: Annotated[list[Transaction], Field(min_length=1, max_length=SETTINGS["max_batch"])],
    request: Request,
) -> list[Result]:
    """Each transaction is scored on its own, exactly as /score would."""
    return [Result(**_score(txn, request)) for txn in txns]


@app.post("/history")
def history(
    txns: Annotated[list[Transaction], Field(min_length=1, max_length=SETTINGS["max_batch"])],
) -> dict[str, int]:
    """Settled payments from the payment ledger. Later scores count them in payee history;
    scoring itself never adds history, so blocked or test requests cannot change it.
    Off on the public API, where anyone could send fake payments."""
    if not history_enabled():
        raise HTTPException(status_code=403, detail="history is disabled on this server")
    return {"added": remember([txn.model_dump() for txn in txns], MODEL_ROOT)}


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
