import json

import pytest

from shelfmark.errors import MalformedRequest, UnknownModel
from shelfmark.models import MultinomialNB
from shelfmark.registry import ModelRegistry
from shelfmark.service import classify_payload
from shelfmark.text import featurize

REVIEWS = [
    ("good service", "praise"),
    ("fast and good", "praise"),
    ("not good", "complaint"),
    ("not fast at all", "complaint"),
]

TRIAGE = [
    ("server down", "outage"),
    ("site down again", "outage"),
    ("invoice wrong", "billing"),
    ("refund the invoice", "billing"),
    ("hello", "chat"),
]


def train(rows):
    texts, labels = zip(*rows)
    return MultinomialNB().fit([featurize(text) for text in texts], list(labels))


def make_registry():
    registry = ModelRegistry()
    registry.register("Feedback Router", train([("anything at all", "legacy")]), aliases=["router"])
    registry.register("feedback_router", train(REVIEWS))
    registry.register("triage", train(TRIAGE))
    return registry


def ask(registry, model, *texts):
    reply = classify_payload(json.dumps({"model": model, "texts": list(texts)}), registry)
    return json.loads(reply)


def test_reply_uses_the_prediction_wire_format():
    registry = make_registry()
    assert ask(registry, "feedback-router", "not good") == {
        "predictions": [
            {"label": "complaint", "p": 0.8394, "alternatives": [{"label": "praise", "p": 0.1606}]}
        ]
    }
    assert ask(registry, "feedback-router") == {"predictions": []}


def test_aliases_case_and_separators_resolve_to_the_latest_version():
    registry = make_registry()
    for ref in (" ROUTER ", "Feedback_Router", "feedback   router"):
        reply = ask(registry, ref, "fast service")
        assert [p["label"] for p in reply["predictions"]] == ["praise"]


def test_version_suffix_selects_an_older_model():
    registry = make_registry()
    assert ask(registry, "router@1", "not good") == {
        "predictions": [{"label": "legacy", "p": 1.0, "alternatives": []}]
    }
    assert ask(registry, "Feedback-Router@2", "not good")["predictions"][0]["label"] == "complaint"


def test_texts_are_featurized_with_negation_scope():
    registry = make_registry()
    reply = ask(registry, "router", "Wasn't good", "not slow, good and fast")
    assert [p["label"] for p in reply["predictions"]] == ["complaint", "praise"]


def test_tied_probabilities_go_to_the_alphabetically_first_label():
    registry = make_registry()
    assert ask(registry, "triage", "thanks") == {
        "predictions": [
            {
                "label": "billing",
                "p": 0.4,
                "alternatives": [{"label": "outage", "p": 0.4}, {"label": "chat", "p": 0.2}],
            }
        ]
    }


def test_unknown_model_or_version_raises_the_registry_error():
    registry = make_registry()
    for ref in ("nonexistent", "router@3", "router@latest", "triage@0"):
        with pytest.raises(UnknownModel):
            ask(registry, ref, "good")


def test_malformed_requests_are_rejected():
    registry = make_registry()
    bad_bodies = [
        "{not json",
        "[1, 2]",
        '{"texts": ["good"]}',
        '{"model": 7, "texts": ["good"]}',
        '{"model": "router"}',
        '{"model": "router", "texts": "good"}',
        '{"model": "router", "texts": ["good", 1]}',
    ]
    for body in bad_bodies:
        with pytest.raises(MalformedRequest):
            classify_payload(body, registry)
