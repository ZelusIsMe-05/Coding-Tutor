"""JSON snapshots of n-gram count tables, pruned for compact storage."""

import json
from typing import Dict, Mapping, Tuple

from gramjar.config import PRUNE_THRESHOLDS

Ngram = Tuple[str, ...]
_KEY_SEP = "\t"


def ngram_key(ngram: Ngram) -> str:
    """String key of an n-gram inside a snapshot: its tokens joined by a tab."""
    return _KEY_SEP.join(ngram)


def split_key(key: str) -> Ngram:
    """Turn a snapshot key back into its n-gram tuple (inverse of ngram_key)."""
    return tuple(key.split(_KEY_SEP))


def encode_snapshot(counts: Mapping[Ngram, int]) -> str:
    """
    Serializes an n-gram count table into the JSON snapshot format that the rest of the module reads back. All n-grams in the table must have the same order; a ValueError is raised for an empty table or for a table that mixes orders. N-grams that are too rare for their order, according to the project's pruning settings, are left out of the snapshot. The snapshot is a JSON object holding the n-gram order under "order", the sum of the kept counts under "total", and the kept counts under "counts", where each n-gram is written as the string key the module uses for n-grams. Object keys are written in sorted order.

    Input-Output Arguments
    :param counts: Mapping[Tuple[str, ...], int]. The count of every n-gram, each n-gram given as a tuple of tokens.
    :return: str. The JSON text of the snapshot.
    """
    orders = {len(ngram) for ngram in counts}
    if len(orders) != 1:
        raise ValueError("a snapshot needs a non-empty table of n-grams of a single order")
    order = orders.pop()
    threshold = PRUNE_THRESHOLDS[min(order, len(PRUNE_THRESHOLDS)) - 1]
    kept = {ngram_key(ngram): count for ngram, count in counts.items() if count > threshold}
    document = {"order": order, "total": sum(kept.values()), "counts": kept}
    return json.dumps(document, sort_keys=True)


def decode_snapshot(payload: str) -> Dict[Ngram, int]:
    """Read a snapshot back into a count table; raise ValueError if a key has the wrong order."""
    document = json.loads(payload)
    order = document["order"]
    table: Dict[Ngram, int] = {}
    for key, count in document["counts"].items():
        ngram = split_key(key)
        if len(ngram) != order:
            raise ValueError(f"snapshot key {key!r} is not a {order}-gram")
        table[ngram] = int(count)
    return table


def snapshot_total(payload: str) -> int:
    """Total of the counts stored in a snapshot, without decoding its keys."""
    return int(json.loads(payload)["total"])
