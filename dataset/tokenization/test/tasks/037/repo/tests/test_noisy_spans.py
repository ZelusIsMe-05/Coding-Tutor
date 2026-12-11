import pytest

from shardline.noise import noisy_spans


def span_texts(text, **kwargs):
    return [text[start:end] for start, end in noisy_spans(text, **kwargs)]


def test_overlapping_noisy_windows_merge_into_one_span():
    text = "Great talk today! http://t.co/x http://t.co/y #ai #ml see you"
    assert noisy_spans(text) == [(11, 57)]
    assert span_texts(text) == ["today! http://t.co/x http://t.co/y #ai #ml see"]


def test_hashtags_weigh_less_than_links():
    assert span_texts("loving it #sun #sea #fun", width=3) == ["#sun #sea #fun"]
    assert span_texts("loving it http://a.io #sea #fun", width=3) == ["it http://a.io #sea #fun"]


def test_shouting_and_punctuation_runs_are_mild_noise():
    text = "WAIT WHAT?! no way..."
    assert span_texts(text, width=3, threshold=0.25) == ["WAIT WHAT?! no"]


def test_links_never_swallow_trailing_punctuation():
    text = "see https://ex.com/a. or www.ex.org!"
    assert noisy_spans(text, width=1, threshold=1.0) == [(4, 20), (25, 35)]
    assert span_texts(text, width=1, threshold=1.0) == ["https://ex.com/a", "www.ex.org"]


def test_separate_noisy_regions_are_reported_in_order():
    text = "http://a.io http://b.io one two three four five http://c.io http://d.io"
    assert span_texts(text, width=2) == [
        "http://a.io http://b.io one",
        "five http://c.io http://d.io",
    ]


def test_texts_shorter_than_the_window_have_no_span():
    assert noisy_spans("#a #b") == []
    assert noisy_spans("") == []
    assert noisy_spans("#a #b", width=2) == [(0, 5)]


def test_width_below_one_is_rejected():
    with pytest.raises(ValueError):
        noisy_spans("http://a.io", width=0)
