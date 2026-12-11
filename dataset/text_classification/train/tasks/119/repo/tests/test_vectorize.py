from satchel.features import BagOfWords

REVIEWS = [
    "Great phone, sooo great!!!",
    "Battery died after 2 days",
    "the screen is great",
]


def fitted(**options):
    return BagOfWords(**options).fit(REVIEWS)


def test_counts_are_sorted_by_column_and_bangs_are_tokens():
    bag = fitted()
    assert bag.vectorize("GREAT great phone!!!") == [(0, 2), (6, 2), (7, 1)]


def test_digit_runs_share_one_column():
    bag = fitted()
    assert bag.vectorize("Died in 10 minutes, 3 times") == [(1, 2), (5, 1)]


def test_elongated_words_are_squeezed_before_lookup():
    bag = fitted()
    assert bag.vectorize("Sooooo good") == [(9, 1)]


def test_binary_records_presence_only():
    bag = fitted()
    assert bag.vectorize("great great great!", binary=True) == [(0, 1), (6, 1)]


def test_text_without_known_tokens_gives_empty_vector():
    bag = fitted()
    assert bag.vectorize("The cat is on the mat") == []


def test_columns_follow_the_fitted_vocabulary():
    bag = fitted(min_df=2)
    assert bag.vectorize("great phone") == [(0, 1)]


def test_custom_stop_words_apply_when_vectorizing():
    bag = fitted(stop_words={"great"})
    assert bag.vectorize("The great screen is great") == [(6, 1), (8, 1), (10, 1)]
