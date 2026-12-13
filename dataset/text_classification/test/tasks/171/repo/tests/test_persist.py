import json
import math

import pytest

from naivete.model import train_naive_bayes
from naivete.persist import ModelFormatError, dump_model, load_model

TRAINING = [
    ("cheap pills buy now", "spam"),
    ("win cash now", "spam"),
    ("meeting notes attached", "ham"),
    ("lunch with the team tomorrow", "ham"),
    ("project meeting moved", "ham"),
]


def handmade_payload(**overrides):
    # Scores in 1/10000 nats: ln 0.4 = -0.9163, ln 0.6 = -0.5108, ln 0.5 = -0.6931,
    # ln 0.1 = -2.3026, ln 0.0625 = -2.7726, ln 0.01 = -4.6052.
    data = {
        "format": 2,
        "labels": ["spam", "ham"],
        "priors": [-9163, -5108],
        "likelihoods": [
            {"cash": -6931, "lunch": -23026},
            {"cash": -27726, "lunch": -9163},
        ],
        "unseen": [-46052, -46052],
    }
    data.update(overrides)
    return json.dumps(data)


def test_scores_are_converted_back_to_natural_logs():
    model = load_model(handmade_payload())
    assert model.log_prior("spam") == pytest.approx(-0.9163)
    assert model.log_likelihood("ham", "lunch") == pytest.approx(-0.9163)
    assert model.log_likelihood("spam", "zebra") == pytest.approx(-4.6052)


def test_labels_keep_their_stored_order():
    model = load_model(handmade_payload())
    assert model.encoder.labels() == ["spam", "ham"]
    assert model.log_prior("ham") == pytest.approx(-0.5108)
    assert model.log_likelihood("spam", "cash") == pytest.approx(-0.6931)


def test_unseen_tokens_use_the_stored_fallback_score():
    model = load_model(handmade_payload())
    scores = model.joint_scores("Zebra cash")
    assert scores["spam"] == pytest.approx(-0.9163 - 4.6052 - 0.6931)
    assert scores["ham"] == pytest.approx(-0.5108 - 4.6052 - 2.7726)
    assert model.predict("lunch") == "ham"


def test_round_trip_preserves_a_trained_model():
    model = train_naive_bayes(TRAINING)
    restored = load_model(dump_model(model))
    assert restored.encoder.labels() == ["ham", "spam"]
    assert restored.log_prior("spam") == pytest.approx(math.log(2 / 5), abs=1e-4)
    for text in ["buy cash now", "team meeting", "pills for lunch", "unknown words only"]:
        assert restored.predict(text) == model.predict(text)


def test_other_format_version_is_rejected():
    with pytest.raises(ModelFormatError):
        load_model(handmade_payload(format=1))


def test_malformed_payloads_are_rejected():
    data = json.loads(handmade_payload())
    del data["unseen"]
    with pytest.raises(ModelFormatError):
        load_model(json.dumps(data))
    with pytest.raises(ModelFormatError):
        load_model("{not json")
    with pytest.raises(ModelFormatError):
        load_model("[2, 3]")
