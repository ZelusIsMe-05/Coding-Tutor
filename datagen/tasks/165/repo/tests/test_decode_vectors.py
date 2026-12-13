import pytest

from quiver.archive import decode_vectors, encode_vectors
from quiver.schema import pack_header, row_struct

VECTORS = {"king": [3.0, 4.0], "queen": [1.0, 0.0], "apple": [0.0, -2.0], "void": [0.0, 0.0]}


def test_round_trip_restores_the_original_vectors():
    decoded = decode_vectors(encode_vectors(VECTORS))
    assert set(decoded) == set(VECTORS)
    for word, vector in VECTORS.items():
        assert decoded[word] == pytest.approx(vector, rel=1e-6, abs=1e-9)


def test_unit_directions_are_returned_without_restoring_norms():
    decoded = decode_vectors(encode_vectors(VECTORS), restore_norms=False)
    assert decoded["king"] == pytest.approx([0.6, 0.8], rel=1e-6)
    assert decoded["apple"] == pytest.approx([0.0, -1.0], rel=1e-6)
    assert decoded["void"] == [0.0, 0.0]


def test_words_keep_the_order_stored_in_the_archive():
    vocab = "zebra\nant".encode("utf-8")
    row = row_struct(2)
    blob = pack_header(2, 2, len(vocab)) + vocab + row.pack(2.0, 1.0, 0.0) + row.pack(0.5, 0.0, 1.0)
    decoded = decode_vectors(blob)
    assert list(decoded) == ["zebra", "ant"]
    assert decoded == {"zebra": [2.0, 0.0], "ant": [0.0, 0.5]}


def test_multibyte_words_survive_the_round_trip():
    vectors = {"naïve": [1.0, 1.0, 0.0], "café": [0.0, 2.0, 0.0], "żółw": [0.0, 0.0, -3.0]}
    decoded = decode_vectors(encode_vectors(vectors))
    assert list(decoded) == ["café", "naïve", "żółw"]
    for word, vector in vectors.items():
        assert decoded[word] == pytest.approx(vector, rel=1e-6, abs=1e-9)


def test_empty_archive_gives_an_empty_dict():
    assert decode_vectors(encode_vectors({})) == {}


def test_foreign_blob_is_rejected():
    with pytest.raises(ValueError):
        decode_vectors(b"WORD2VEC 3 2\nking 3.0 4.0\n")
