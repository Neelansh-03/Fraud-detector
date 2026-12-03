import io
import json
import sys

import pytest

from src.log import get_logger


def lines(capsys: pytest.CaptureFixture[str]) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().err.splitlines()]


def test_each_event_is_one_json_line_with_its_fields(capsys: pytest.CaptureFixture[str]) -> None:
    logger = get_logger("test.fields")
    logger.info("model_loaded", run_id="abc", rows=3)
    logger.warning("slow", latency_ms=1200.5)
    first, second = lines(capsys)
    assert first["event"] == "model_loaded" and first["level"] == "INFO"
    assert first["run_id"] == "abc" and first["rows"] == 3
    assert first["logger"] == "test.fields" and first["time"].endswith("+00:00")
    assert second["level"] == "WARNING" and second["latency_ms"] == 1200.5


def test_errors_carry_the_traceback(capsys: pytest.CaptureFixture[str]) -> None:
    logger = get_logger("test.errors")
    try:
        raise ValueError("bad value")
    except ValueError:
        logger.exception("crashed", request_id="r1")
    (line,) = lines(capsys)
    assert line["level"] == "ERROR" and line["request_id"] == "r1"
    assert "ValueError: bad value" in line["error"]


def test_asking_twice_does_not_print_twice(capsys: pytest.CaptureFixture[str]) -> None:
    get_logger("test.twice")
    get_logger("test.twice").info("once")
    assert len(lines(capsys)) == 1


def test_values_json_cannot_hold_are_written_as_text(capsys: pytest.CaptureFixture[str]) -> None:
    get_logger("test.text").info("odd", value={1, 2}.__class__)
    assert lines(capsys)[0]["value"] == "<class 'set'>"


def test_a_closed_earlier_stream_does_not_break_logging(capsys: pytest.CaptureFixture[str]) -> None:
    logger = get_logger("test.closed")
    old, sys.stderr = sys.stderr, io.StringIO()
    logger.info("first")
    sys.stderr.close()
    sys.stderr = old
    logger.info("second")
    assert [line["event"] for line in lines(capsys)] == ["second"]
