"""JSON persistence for trained Naive Bayes models.

Scores are written as fixed-point integers so that saved models stay compact and diff cleanly.
"""

import json
from typing import Any, Dict

from naivete.labels import LabelEncoder
from naivete.model import NaiveBayesModel

FORMAT_VERSION = 2
REQUIRED_FIELDS = ("format", "labels", "priors", "likelihoods", "unseen")
_FIXED_POINT = 10_000


class ModelFormatError(ValueError):
    """Raised when a serialized model is malformed or written in another format version."""


def _to_fixed(log_prob: float) -> int:
    """Encode a natural-log probability as an integer number of 1/10000 nats."""
    return round(log_prob * _FIXED_POINT)


def _from_fixed(units: int) -> float:
    """Decode an integer number of 1/10000 nats back into a natural-log probability."""
    return units / _FIXED_POINT


def dump_model(model: NaiveBayesModel) -> str:
    """Serialize a model to compact JSON; the per-label lists follow the encoder's index order."""
    data: Dict[str, Any] = {
        "format": FORMAT_VERSION,
        "labels": model.encoder.labels(),
        "priors": [_to_fixed(p) for p in model.priors],
        "likelihoods": [{tok: _to_fixed(lp) for tok, lp in sorted(table.items())}
                        for table in model.likelihoods],
        "unseen": [_to_fixed(u) for u in model.unseen],
    }
    return json.dumps(data, separators=(",", ":"))


def load_model(payload: str) -> NaiveBayesModel:
    """
    Rebuilds a classifier from JSON text written by this module's serializer. The payload must decode to a JSON object that has every field the format requires and the current format version; text that is not valid JSON, a value that is not an object, a missing field or another format version raises the module's format error. Labels keep the index order in which they were stored (they are not re-sorted), and all stored scores (priors, per-label token likelihoods and unseen-token scores), which are saved in a compact fixed-point form, are converted back into natural-log probabilities.

    Input-Output Arguments
    :param payload: str. JSON text of a serialized model.
    :return: NaiveBayesModel. The restored model, with its per-label scores indexed like the stored labels.
    """
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ModelFormatError(f"payload is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ModelFormatError("payload must be a JSON object")
    missing = [field for field in REQUIRED_FIELDS if field not in data]
    if missing:
        raise ModelFormatError(f"missing fields: {', '.join(missing)}")
    if data["format"] != FORMAT_VERSION:
        raise ModelFormatError(f"unsupported format version {data['format']!r}")
    encoder = LabelEncoder.from_classes(data["labels"])
    priors = [_from_fixed(units) for units in data["priors"]]
    likelihoods = [{token: _from_fixed(units) for token, units in table.items()}
                   for table in data["likelihoods"]]
    unseen = [_from_fixed(units) for units in data["unseen"]]
    return NaiveBayesModel(encoder, priors, likelihoods, unseen)


def vocabulary_size(payload: str) -> int:
    """Return the number of distinct tokens that a serialized model has likelihoods for."""
    model = load_model(payload)
    return len(set().union(*model.likelihoods))
