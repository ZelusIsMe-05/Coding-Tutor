"""Reading the JSON exports written by the annotation front end."""

import json
from typing import Dict, Tuple

SpanKey = Tuple[int, int]


class ExportError(ValueError):
    """An export is not valid JSON or lacks a required field."""


def read_export(payload: str) -> Tuple[str, Dict[SpanKey, str]]:
    """Decode one annotator's export into (document id, {(start, end): label}).

    Exports look like {"doc": "d7", "annotator": "kim", "spans": [{"s": 0, "e": 5, "tag": "per"}]}.
    Labels are upper-cased; when the same span occurs twice the later label wins.
    """
    try:
        data = json.loads(payload)
        spans = {
            (int(item["s"]), int(item["e"])): str(item["tag"]).upper()
            for item in data["spans"]
        }
        return str(data["doc"]), spans
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ExportError(f"malformed export: {exc}") from exc


def annotator_of(payload: str) -> str:
    """Name of the annotator who produced an export, or "" when it was not recorded."""
    return str(json.loads(payload).get("annotator", ""))
