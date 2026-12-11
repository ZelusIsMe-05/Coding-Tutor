import pytest

from semfield.store import VectorStore


def animal_store():
    # Insertion order is the frequency order of the vocabulary.
    return VectorStore.from_mapping({
        "cat": [1.0, 0.0, 0.0],
        "dog": [0.9, 0.1, 0.0],
        "car": [0.0, 1.0, 0.0],
        "kitten": [1.0, 0.5, 0.0],
        "blank": [0.0, 0.0, 0.0],
        "tiger": [0.6, 0.0, 0.8],
    })


def words(pairs):
    return [word for word, _ in pairs]


def test_neighbours_are_ranked_by_cosine_without_query_or_zero_vectors():
    result = animal_store().nearest("cat")
    assert words(result) == ["dog", "kitten", "tiger", "car"]
    assert [sim for _, sim in result] == pytest.approx([0.9938837, 0.8944272, 0.6, 0.0], abs=1e-6)


def test_near_ties_within_reporting_precision_go_to_the_more_frequent_word():
    store = VectorStore.from_mapping({
        "river": [1.0, 0.0],
        "bank": [1.0, 0.0134],
        "stream": [1.0, 0.011],
        "money": [0.2, 1.0],
    })
    result = store.nearest("river")
    assert words(result) == ["bank", "stream", "money"]
    assert result[0][1] == pytest.approx(0.9999102, abs=1e-6)
    assert result[1][1] == pytest.approx(0.9999395, abs=1e-6)


def test_exact_ties_follow_row_order_not_alphabetical_order():
    store = VectorStore.from_mapping({
        "sun": [0.0, 1.0],
        "warm": [1.0, 1.0],
        "bright": [1.0, 1.0],
        "moon": [0.3, 1.0],
    })
    assert words(store.nearest("sun")) == ["moon", "warm", "bright"]


def test_k_limits_the_number_of_neighbours():
    assert words(animal_store().nearest("cat", k=2)) == ["dog", "kitten"]


def test_all_zero_query_vector_has_no_neighbours():
    assert animal_store().nearest("blank") == []


def test_store_loaded_from_bytes_gives_the_same_neighbours():
    original = animal_store()
    loaded = VectorStore.from_bytes(original.to_bytes())
    assert loaded.nearest("cat", k=2) == original.nearest("cat", k=2)
    assert words(loaded.nearest("tiger", k=1)) == ["cat"]


def test_invalid_queries_are_rejected():
    store = animal_store()
    with pytest.raises(KeyError):
        store.nearest("unicorn")
    with pytest.raises(ValueError):
        store.nearest("cat", k=0)
