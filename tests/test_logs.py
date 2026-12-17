import json
import logging

from pmm.logs import JsonFormatter


def test_json_formatter_keeps_known_fields_and_drops_others() -> None:
    record = logging.LogRecord("pmm.api", logging.INFO, __file__, 1, "request", None, None)
    record.status = 200
    record.secret = "x"

    entry = json.loads(JsonFormatter().format(record))

    assert (entry["message"], entry["status"], entry["level"]) == ("request", 200, "INFO")
    assert "secret" not in entry
