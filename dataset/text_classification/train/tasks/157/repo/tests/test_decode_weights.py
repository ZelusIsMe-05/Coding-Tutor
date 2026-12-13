import math
import struct

import pytest

from bagpipe.logistic import LogisticScorer

LN10 = math.log(10.0)


def record(name: str, raw: int) -> bytes:
    encoded = name.encode("utf-8")
    return struct.pack("<B", len(encoded)) + encoded + struct.pack("<i", raw)


def spam_scorer() -> LogisticScorer:
    return LogisticScorer(bias=0.25, weights={"win": LN10, "invoice": -0.5})


def test_hand_built_blob_is_converted_to_nats():
    blob = struct.pack("<Hi", 2, -1000) + record("free", 1500) + record("meeting", -250)
    bias, weights = LogisticScorer().decode_weights(blob)
    assert bias == pytest.approx(-2.302585093)
    assert weights == pytest.approx({"free": 3.453877639, "meeting": -0.575646273})
    assert list(weights) == ["free", "meeting"]


def test_round_trip_keeps_weights_within_one_storage_step():
    bias, weights = LogisticScorer().decode_weights(spam_scorer().to_bytes())
    assert bias == pytest.approx(0.250981775, abs=1e-8)
    assert weights == pytest.approx({"invoice": -0.499660965, "win": 2.302585093}, abs=1e-8)
    assert list(weights) == ["invoice", "win"]


def test_name_lengths_count_utf8_bytes():
    blob = struct.pack("<Hi", 2, 0) + record("café", 0) + record("naïve", 2000)
    bias, weights = LogisticScorer().decode_weights(blob)
    assert bias == 0.0
    assert weights == pytest.approx({"café": 0.0, "naïve": 4.605170186})


def test_empty_model_has_only_a_bias():
    bias, weights = LogisticScorer().decode_weights(struct.pack("<Hi", 0, 500))
    assert bias == pytest.approx(1.151292546)
    assert weights == {}


def test_truncated_blob_raises_value_error():
    blob = spam_scorer().to_bytes()
    assert len(blob) == 26
    for cut in (3, 10, 18, 25):
        with pytest.raises(ValueError):
            LogisticScorer().decode_weights(blob[:cut])


def test_leftover_bytes_are_rejected():
    blob = spam_scorer().to_bytes() + b"\x00"
    with pytest.raises(ValueError):
        LogisticScorer().decode_weights(blob)


def test_repeated_feature_is_rejected():
    blob = struct.pack("<Hi", 2, 0) + record("spam", 100) + record("spam", 200)
    with pytest.raises(ValueError):
        LogisticScorer().decode_weights(blob)


def test_scorer_loaded_from_bytes_keeps_its_margins():
    original = LogisticScorer(bias=-1.0, weights={"free": 2.0, "prize": 1.5})
    loaded = LogisticScorer.from_bytes(original.to_bytes())
    assert loaded.margin({"free": 1, "prize": 1}) == pytest.approx(2.5, abs=5e-3)
    assert loaded.margin({}) == pytest.approx(-1.0, abs=5e-3)
    assert original.weights == {"free": 2.0, "prize": 1.5}
