from datetime import datetime, timedelta

import pytest

from epochal.cooccur import Post, weigh_contexts

NOW = datetime(2024, 3, 10, 12, 0)


def test_fresh_post_pairs_words_inside_the_window_symmetrically():
    table = weigh_contexts([Post("alpha beta gamma delta", NOW)], NOW, window=2)
    assert table == {
        "alpha": {"beta": 1.0, "gamma": 1.0},
        "beta": {"alpha": 1.0, "gamma": 1.0, "delta": 1.0},
        "gamma": {"alpha": 1.0, "beta": 1.0, "delta": 1.0},
        "delta": {"beta": 1.0, "gamma": 1.0},
    }


def test_weight_halves_per_half_life_counting_whole_days_only():
    posts = [
        Post("solar panel", NOW - timedelta(days=2)),
        Post("solar panel", NOW - timedelta(days=4, hours=20)),
        Post("solar panel", NOW - timedelta(hours=23)),
    ]
    table = weigh_contexts(posts, NOW, half_life=timedelta(days=2))
    assert table["solar"]["panel"] == pytest.approx(1.75)
    assert table["panel"]["solar"] == pytest.approx(1.75)


def test_posts_published_after_as_of_are_ignored():
    posts = [
        Post("late news", NOW + timedelta(minutes=5)),
        Post("early news", NOW - timedelta(days=1)),
    ]
    table = weigh_contexts(posts, NOW, half_life=timedelta(days=1))
    assert table == {"early": {"news": 0.5}, "news": {"early": 0.5}}


def test_tokens_are_cleaned_with_the_package_rules():
    table = weigh_contexts([Post("Soooo GOOD!!! covid19 2024 --vibes--", NOW)], NOW, window=1)
    assert table == {
        "soo": {"good": 1.0},
        "good": {"soo": 1.0, "covid#": 1.0},
        "covid#": {"good": 1.0, "vibes": 1.0},
        "vibes": {"covid#": 1.0},
    }


def test_links_share_a_placeholder_and_identical_words_are_not_paired():
    table = weigh_contexts([Post("read https://Example.org/x?id=7 read now", NOW)], NOW, window=2)
    assert table == {
        "read": {"<url>": 2.0, "now": 1.0},
        "<url>": {"read": 2.0, "now": 1.0},
        "now": {"<url>": 1.0, "read": 1.0},
    }


def test_window_must_be_positive():
    with pytest.raises(ValueError):
        weigh_contexts([Post("a b", NOW)], NOW, window=0)
