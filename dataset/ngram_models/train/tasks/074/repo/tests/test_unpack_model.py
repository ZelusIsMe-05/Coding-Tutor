import struct

import pytest

from gramvault.binary import pack_model, unpack_model
from gramvault.errors import ModelFormatError
from gramvault.model import NgramModel
from gramvault.smoothing import AddK, MaximumLikelihood


def hand_blob(code, magic=b"GVM2"):
    """Bigram model over a, b, c with counts ab=3, ac=1, ba=2, written field by field."""
    header = struct.pack("<4sBBHI", magic, 2, code, 3, 3)
    vocab = b"".join(bytes([len(word)]) + word.encode("utf-8") for word in ("a", "b", "c"))
    entries = (
        struct.pack("<2HI", 0, 1, 3)
        + struct.pack("<2HI", 0, 2, 1)
        + struct.pack("<2HI", 1, 0, 2)
    )
    return header + vocab + entries


def test_hand_written_blob_is_decoded():
    model = unpack_model(hand_blob(0))
    assert model.order == 2
    assert model.vocab == ("a", "b", "c")
    assert model.counts == {("a", "b"): 3, ("a", "c"): 1, ("b", "a"): 2}
    assert model.smoother == MaximumLikelihood()
    assert model.prob("b", ["a"]) == pytest.approx(0.75)


def test_smoothing_code_is_resolved_through_the_registry():
    jeffreys = unpack_model(hand_blob(7))
    assert jeffreys.smoother == AddK(k=0.5)
    assert jeffreys.prob("b", ["a"]) == pytest.approx(3.5 / 5.5)
    assert jeffreys.prob("c", ["b"]) == pytest.approx(0.5 / 3.5)
    laplace = unpack_model(hand_blob(1))
    assert laplace.smoother == AddK(k=1.0)
    assert laplace.prob("b", ["a"]) == pytest.approx(4 / 7)


def test_round_trip_through_the_serializer():
    sentences = [["the", "cat", "sat"], ["the", "cat", "ran"], ["café", "noir"]]
    original = NgramModel.train(sentences, order=2, smoother=AddK(k=0.5))
    restored = unpack_model(pack_model(original))
    assert restored.order == 2
    assert restored.vocab == ("café", "cat", "noir", "ran", "sat", "the")
    assert restored.counts == {
        ("the", "cat"): 2,
        ("cat", "sat"): 1,
        ("cat", "ran"): 1,
        ("café", "noir"): 1,
    }
    assert restored.smoother == AddK(k=0.5)


def test_unknown_smoothing_code_is_rejected():
    with pytest.raises(ModelFormatError):
        unpack_model(hand_blob(3))


def test_wrong_magic_is_rejected():
    with pytest.raises(ModelFormatError):
        unpack_model(hand_blob(0, magic=b"GVM1"))


def test_blob_shorter_than_the_header_is_rejected():
    with pytest.raises(ModelFormatError):
        unpack_model(b"GVM2\x02\x00")


def test_trailing_bytes_are_rejected():
    with pytest.raises(ModelFormatError):
        unpack_model(hand_blob(0) + b"\x00")
