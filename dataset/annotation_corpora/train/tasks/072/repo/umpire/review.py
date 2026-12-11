"""Adjudication queue: what two annotators disagree on, in review order."""

import json
from typing import Dict, List, Optional, Tuple

from umpire.exports import read_export
from umpire.priority import review_key

SpanKey = Tuple[int, int]


def compare_spans(first: Dict[SpanKey, str], second: Dict[SpanKey, str]) -> List[dict]:
    """One dispute record per span on which two annotators disagree, by position.

    Records look like {"start": 4, "end": 9, "kind": "clash", "labels": ["PER", "ORG"]}:
    kind is "clash" when both marked the span with different labels and "missing"
    when only one marked it, in which case the absent side's label is None.
    """
    disputes = []
    for start, end in sorted(first.keys() | second.keys()):
        left, right = first.get((start, end)), second.get((start, end))
        if left == right:
            continue
        kind = "clash" if left is not None and right is not None else "missing"
        disputes.append({"start": start, "end": end, "kind": kind, "labels": [left, right]})
    return disputes


def review_queue(first: str, second: str, limit: Optional[int] = None) -> str:
    """
    Builds the adjudication queue for two annotators' exports of the same document and returns it as JSON text. Both exports are decoded the way the project reads front-end exports, so labels that differ only in letter case agree. Every span the annotators disagree on becomes one dispute record in the module's record format, and the records are listed in the project's review order. The JSON object holds the document id under "doc", the number of disputes found under "total", and the records under "disputes", keeping only the first `limit` records when a limit is given. Raises ValueError when limit is smaller than 1 or when the two exports describe different documents.

    Input-Output Arguments
    :param first: str. JSON export written for the first annotator.
    :param second: str. JSON export written for the second annotator.
    :param limit: Optional[int], optional. Maximum number of dispute records to keep. Defaults to None, which keeps all of them.
    :return: str. The queue as a JSON object.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    doc_id, first_spans = read_export(first)
    other_doc, second_spans = read_export(second)
    if doc_id != other_doc:
        raise ValueError(f"exports describe different documents: {doc_id!r} and {other_doc!r}")
    disputes = sorted(compare_spans(first_spans, second_spans), key=review_key)
    total = len(disputes)
    if limit is not None:
        disputes = disputes[:limit]
    return json.dumps({"doc": doc_id, "total": total, "disputes": disputes})


def queue_total(queue_json: str) -> int:
    """Number of disputes found when a serialized queue was built, including any cut by its limit."""
    return int(json.loads(queue_json)["total"])
