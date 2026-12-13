import pytest

from gleaner.corpus import LabelSetError, encode_examples, read_examples


def test_labels_are_ranked_by_support_then_name():
    examples = [
        ("card declined", "billing"),
        ("site is down", "outage"),
        ("refund please", "billing"),
        ("reset my password", "account"),
        ("cannot log in", "account"),
        ("502 errors", "outage"),
        ("charged twice", "billing"),
        ("api timeouts", "outage"),
        ("change my email", "account"),
        ("invoice missing", "billing"),
    ]
    encoded, names = encode_examples(examples)
    assert names == ["billing", "account", "outage"]
    assert encoded == [
        ("card declined", 0),
        ("site is down", 2),
        ("refund please", 0),
        ("reset my password", 1),
        ("cannot log in", 1),
        ("502 errors", 2),
        ("charged twice", 0),
        ("api timeouts", 2),
        ("change my email", 1),
        ("invoice missing", 0),
    ]


def test_label_spellings_are_merged_before_counting():
    examples = [
        ("card declined", "Billing Issue"),
        ("refund please", "billing_issue"),
        ("charged twice", " billing-issue "),
        ("site is down", "Outage"),
        ("502 errors", "outage"),
        ("api timeouts", "OUTAGE"),
    ]
    encoded, names = encode_examples(examples)
    assert names == ["billing-issue", "outage"]
    assert [label_id for _, label_id in encoded] == [0, 0, 0, 1, 1, 1]


def test_labels_below_minimum_support_are_dropped_with_their_examples():
    examples = [
        ("card declined", "billing"),
        ("love the app", "praise"),
        ("refund please", "billing"),
        ("site is down", "outage"),
        ("great support", "praise"),
        ("charged twice", "billing"),
        ("502 errors", "outage"),
        ("hello there", "misc"),
        ("api timeouts", "outage"),
    ]
    encoded, names = encode_examples(examples)
    assert names == ["billing", "outage"]
    assert encoded == [
        ("card declined", 0),
        ("refund please", 0),
        ("site is down", 1),
        ("charged twice", 0),
        ("502 errors", 1),
        ("api timeouts", 1),
    ]


def test_blank_labels_are_ignored():
    examples = [
        ("a", "billing"),
        ("b", " "),
        ("c", "outage"),
        ("d", "billing"),
        ("e", "--"),
        ("f", "outage"),
        ("g", "billing"),
        ("h", "__"),
        ("i", "outage"),
    ]
    encoded, names = encode_examples(examples)
    assert names == ["billing", "outage"]
    assert [text for text, _ in encoded] == ["a", "c", "d", "f", "g", "i"]


def test_too_few_supported_labels_raise_label_set_error():
    examples = [
        ("card declined", "billing"),
        ("refund please", "Billing"),
        ("charged twice", "BILLING"),
        ("site is down", "outage"),
        ("502 errors", "outage"),
    ]
    with pytest.raises(LabelSetError) as excinfo:
        encode_examples(examples)
    assert excinfo.value.surviving == ("billing",)


def test_empty_input_raises_label_set_error_with_no_survivors():
    with pytest.raises(LabelSetError) as excinfo:
        encode_examples([])
    assert excinfo.value.surviving == ()


def test_examples_can_come_from_a_one_shot_reader():
    lines = [
        "# exported from the ticket tracker\n",
        "Billing\tcard declined\n",
        "Outage\tsite is down\n",
        "\n",
        "billing\trefund please\n",
        "outage\t502 errors\n",
        "BILLING\tcharged twice\n",
        "Outage\tapi timeouts\n",
    ]
    encoded, names = encode_examples(read_examples(lines))
    assert names == ["billing", "outage"]
    assert encoded == [
        ("card declined", 0),
        ("site is down", 1),
        ("refund please", 0),
        ("502 errors", 1),
        ("charged twice", 0),
        ("api timeouts", 1),
    ]
