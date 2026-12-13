import pytest

from mailsort.bayes import NaiveBayesClassifier


def fitted(labels):
    texts = [f"message number {i} about offers and invoices" for i in range(len(labels))]
    return NaiveBayesClassifier().fit(texts, labels)


def test_labels_are_written_most_frequent_first():
    clf = fitted(["spam", "ham", "spam", "promo", "spam", "promo"])
    rows = NaiveBayesClassifier.read_label_table(clf.export_label_table())
    assert rows == [(0, "spam", 3), (1, "promo", 2), (2, "ham", 1)]


def test_count_ties_are_ordered_ignoring_case():
    clf = fitted(["Spam", "ham", "Spam", "ham", "Work"])
    rows = NaiveBayesClassifier.read_label_table(clf.export_label_table())
    assert [name for _, name, _ in rows] == ["ham", "Spam", "Work"]


def test_labels_differing_only_in_case_fall_back_to_exact_name():
    clf = fitted(["spam", "Ads", "Spam"])
    rows = NaiveBayesClassifier.read_label_table(clf.export_label_table())
    assert [name for _, name, _ in rows] == ["Ads", "Spam", "spam"]


def test_records_use_the_wire_format():
    clf = fitted(["ham", "spam", "ham"])
    assert clf.export_label_table() == b"\x03\x00\x02ham" + b"\x04\x00\x01spam"


def test_min_docs_drops_rare_labels():
    clf = fitted(["spam", "ham", "spam", "promo", "spam", "promo"])
    rows = NaiveBayesClassifier.read_label_table(clf.export_label_table(min_docs=2))
    assert rows == [(0, "spam", 3), (1, "promo", 2)]
    assert clf.export_label_table(min_docs=4) == b""


def test_name_length_is_counted_in_utf8_bytes():
    clf = fitted(["positif", "négatif"])
    blob = clf.export_label_table()
    assert blob == b"\x08\x00\x01" + "négatif".encode("utf-8") + b"\x07\x00\x01positif"
    assert NaiveBayesClassifier.read_label_table(blob) == [(0, "négatif", 1), (1, "positif", 1)]


def test_invalid_min_docs_and_unfitted_model_are_rejected():
    clf = fitted(["spam", "ham"])
    with pytest.raises(ValueError):
        clf.export_label_table(min_docs=0)
    with pytest.raises(ValueError):
        NaiveBayesClassifier().export_label_table()
