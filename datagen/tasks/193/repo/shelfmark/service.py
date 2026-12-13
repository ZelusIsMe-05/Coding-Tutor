"""JSON endpoints of the shelfmark document-routing service.

Every handler takes the raw request body (a JSON string) and returns the reply body as a
JSON string, so the HTTP layer only has to move text around.
"""

import json
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

from shelfmark.errors import MalformedRequest, ShelfmarkError
from shelfmark.models import MultinomialNB
from shelfmark.registry import ModelRegistry, canonical_name
from shelfmark.text import featurize

SCORE_DIGITS = 4  # decimal places kept for every probability written to a reply


@dataclass(frozen=True)
class Prediction:
    """The outcome for one text: the winning label, its probability and the ranked distribution."""

    label: str
    confidence: float
    ranked: Tuple[Tuple[str, float], ...]

    @classmethod
    def from_distribution(cls, distribution: Mapping[str, float]) -> "Prediction":
        """Rank labels by probability, highest first and ties alphabetically, and keep the top one."""
        if not distribution:
            raise ValueError("cannot predict from an empty distribution")
        ranked = tuple(sorted(distribution.items(), key=lambda item: (-item[1], item[0])))
        label, confidence = ranked[0]
        return cls(label, confidence, ranked)

    @property
    def margin(self) -> float:
        """Probability gap between the winner and the runner-up (the full confidence if alone)."""
        if len(self.ranked) < 2:
            return self.confidence
        return self.confidence - self.ranked[1][1]


class PredictionEncoder(json.JSONEncoder):
    """JSON encoder that writes Prediction objects in the service's wire format.

    A prediction becomes {"label": ..., "p": ..., "alternatives": [{"label": ..., "p": ...}]},
    where the alternatives are the other labels in rank order and every probability is rounded.
    """

    def default(self, obj):
        if isinstance(obj, Prediction):
            return {
                "label": obj.label,
                "p": round(obj.confidence, SCORE_DIGITS),
                "alternatives": [
                    {"label": label, "p": round(p, SCORE_DIGITS)} for label, p in obj.ranked[1:]
                ],
            }
        return super().default(obj)


def _error_reply(error: ShelfmarkError) -> str:
    """Encode a service error as the JSON body sent back to the client."""
    return json.dumps({"error": type(error).__name__, "message": str(error)})


def _examples(request: Mapping, field: str = "examples") -> Tuple[List[str], List[str]]:
    """Split a request's list of {"text", "label"} objects into parallel text and label lists."""
    rows = request.get(field)
    if not isinstance(rows, list) or not rows:
        raise MalformedRequest(f"request needs a non-empty '{field}' list")
    texts, labels = [], []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) \
                or not isinstance(row.get("label"), str):
            raise MalformedRequest("every example needs a string 'text' and a string 'label'")
        texts.append(row["text"])
        labels.append(row["label"])
    return texts, labels


def train_payload(payload: str, registry: ModelRegistry) -> str:
    """Fit a model from a JSON training request, register it and describe the new version."""
    try:
        request = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise MalformedRequest(f"request is not valid JSON: {exc.msg}") from exc
    if not isinstance(request, dict) or not isinstance(request.get("model"), str):
        raise MalformedRequest("request needs a 'model' string")
    texts, labels = _examples(request)
    model = MultinomialNB(alpha=float(request.get("alpha", 1.0)))
    model.fit([featurize(text) for text in texts], labels)
    version = registry.register(request["model"], model, aliases=request.get("aliases", ()))
    return json.dumps({"model": canonical_name(request["model"]), "version": version,
                       "labels": model.labels})


def describe_payload(registry: ModelRegistry) -> str:
    """List every registered model with its number of versions."""
    models = [{"name": name, "versions": registry.version_count(name)} for name in registry.names()]
    return json.dumps({"models": models})


def classify_payload(payload: str, registry: ModelRegistry) -> str:
    """
    Answers a classification request sent as JSON. The request must be a JSON object with a "model" string, which is resolved through the registry exactly as every other endpoint resolves model references (aliases, letter case, separators and version suffixes are honored), and a "texts" list of strings. Each text is turned into features with the project's standard featurizer and scored by the model's posterior distribution; the winning label is the most probable one, ties going to the alphabetically first label. The reply is a JSON object whose "predictions" list holds one prediction per text, in input order, written in the service's standard prediction wire format. A body that is not valid JSON, is not an object, has no "model" string, or has no "texts" list made only of strings is rejected with the service's malformed-request error; an unknown model reference propagates the registry's lookup error.

    Input-Output Arguments
    :param payload: str. The raw JSON request body.
    :param registry: ModelRegistry. The registry that holds the trained models.
    :return: str. The JSON reply body.
    """
    try:
        request = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise MalformedRequest(f"request is not valid JSON: {exc.msg}") from exc
    if not isinstance(request, dict) or not isinstance(request.get("model"), str):
        raise MalformedRequest("request needs a 'model' string")
    texts = request.get("texts")
    if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
        raise MalformedRequest("request needs a 'texts' list of strings")
    model = registry.resolve(request["model"])
    predictions = [Prediction.from_distribution(model.posterior(featurize(text))) for text in texts]
    return json.dumps({"predictions": predictions}, cls=PredictionEncoder)


def _precision_recall_f1(gold: Sequence[str], predicted: Sequence[str], label: str) -> Tuple[float, float, float]:
    """Precision, recall and F1 of one label, with 0.0 wherever a denominator is zero."""
    tp = sum(1 for g, p in zip(gold, predicted) if g == label and p == label)
    n_pred = sum(1 for p in predicted if p == label)
    n_gold = sum(1 for g in gold if g == label)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_payload(payload: str, registry: ModelRegistry) -> str:
    """Classify labeled examples and report accuracy plus per-label precision, recall and F1."""
    try:
        request = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise MalformedRequest(f"request is not valid JSON: {exc.msg}") from exc
    if not isinstance(request, dict):
        raise MalformedRequest("request must be a JSON object")
    texts, gold = _examples(request)
    reply = json.loads(classify_payload(json.dumps({"model": request.get("model"), "texts": texts}),
                                        registry))
    predicted = [item["label"] for item in reply["predictions"]]
    report = {}
    for label in sorted(set(gold) | set(predicted)):
        scores = _precision_recall_f1(gold, predicted, label)
        report[label] = {name: round(value, SCORE_DIGITS)
                         for name, value in zip(("precision", "recall", "f1"), scores)}
    accuracy = sum(g == p for g, p in zip(gold, predicted)) / len(gold)
    return json.dumps({"accuracy": round(accuracy, SCORE_DIGITS), "labels": report}, sort_keys=True)


HANDLERS: Dict[str, Callable[[str, ModelRegistry], str]] = {
    "classify": classify_payload,
    "train": train_payload,
    "evaluate": evaluate_payload,
}


def dispatch(endpoint: str, payload: str, registry: ModelRegistry) -> str:
    """Run the handler for an endpoint and turn service errors into JSON error replies."""
    if endpoint == "describe":
        return describe_payload(registry)
    handler = HANDLERS.get(endpoint)
    if handler is None:
        return json.dumps({"error": "UnknownEndpoint", "message": endpoint})
    try:
        return handler(payload, registry)
    except ShelfmarkError as exc:
        return _error_reply(exc)
