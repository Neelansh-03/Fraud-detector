"""One way to log: one JSON object per line on standard error, so programs can read the logs.

Use: logger = get_logger(__name__); logger.info("model_loaded", run_id=run_id)
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from src.load import read_config


class JsonFormatter(logging.Formatter):
    """Time, level, logger, event and any extra fields; the traceback if there was an error."""

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps(line, default=str)


class _StderrHandler(logging.StreamHandler):
    """Write to whatever sys.stderr is now, so redirected output (as in tests) is followed."""

    def emit(self, record: logging.LogRecord) -> None:
        # Assign, not setStream(): that flushes the old stream, which may be closed by now.
        self.stream = sys.stderr
        super().emit(record)


class Logger:
    """Log named events with keyword fields."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def info(self, event: str, **fields: Any) -> None:
        self._logger.info(event, extra={"fields": fields})

    def warning(self, event: str, **fields: Any) -> None:
        self._logger.warning(event, extra={"fields": fields})

    def exception(self, event: str, **fields: Any) -> None:
        """Log an error with the traceback of the exception being handled."""
        self._logger.exception(event, extra={"fields": fields})


def get_logger(name: str) -> Logger:
    """The JSON logger for one module; the level comes from config.yaml (logging.level)."""
    logger = logging.getLogger(name)
    if not any(isinstance(h, _StderrHandler) for h in logger.handlers):
        handler = _StderrHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False  # one line per event, not a second copy from the root logger
    logger.setLevel(read_config()["logging"]["level"])
    return Logger(logger)
