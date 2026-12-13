"""Recency-weighted co-occurrence tables and the vector comparisons built on them."""

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Tuple

from epochal.clean import normalize_token

DAY = timedelta(days=1)

Table = Dict[str, Dict[str, float]]


@dataclass(frozen=True)
class Post:
    """One timestamped message from a monitored feed."""

    text: str
    published: datetime


def posts_between(posts: Iterable[Post], start: datetime, end: datetime) -> List[Post]:
    """Posts published in the half-open interval [start, end), oldest first."""
    chosen = [post for post in posts if start <= post.published < end]
    return sorted(chosen, key=lambda post: post.published)


def decay_weight(age: timedelta, half_life: timedelta) -> float:
    """Weight of evidence that is `age` old: it halves every `half_life`.

    Only whole elapsed days count, so anything younger than a day keeps full weight.
    """
    if half_life <= timedelta(0):
        raise ValueError("half_life must be positive")
    whole_days = age // DAY
    return 0.5 ** ((whole_days * DAY) / half_life)


def weigh_contexts(posts: Iterable[Post], as_of: datetime,
                   half_life: timedelta = timedelta(days=7), window: int = 2) -> Table:
    """
    Builds a symmetric co-occurrence table in which recent posts count more than old ones. Each post's words are cleaned the same way as everywhere else in the package, and tokens that clean to nothing are dropped before positions are counted. Every two words at most `window` positions apart in the same post co-occur, and each such pair adds the post's recency weight in both directions; a word paired with an identical word is skipped. The recency weight halves every `half_life` of the post's age at `as_of`, measured the way the package ages all evidence. Posts published after `as_of` are ignored.

    Input-Output Arguments
    :param posts: Iterable[Post]. The posts to count, each with its text and publication time.
    :param as_of: datetime. The moment the table describes; ages are measured back from it.
    :param half_life: timedelta, optional. Age after which a post's weight has halved. Defaults to seven days.
    :param window: int, optional. How many following words each word is paired with. Must be at least 1, otherwise ValueError is raised. Defaults to 2.
    :return: Table. Maps each word to a dict from its context words to their summed weights; words that never co-occur are absent.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    table: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for post in posts:
        age = as_of - post.published
        if age < timedelta(0):
            continue
        weight = decay_weight(age, half_life)
        words = [word for word in (normalize_token(raw) for raw in post.text.split()) if word]
        for i, word in enumerate(words):
            for other in words[i + 1:i + 1 + window]:
                if other == word:
                    continue
                table[word][other] += weight
                table[other][word] += weight
    return {word: dict(row) for word, row in table.items()}


def positive_pmi(table: Table) -> Table:
    """Reweight a co-occurrence table with positive pointwise mutual information."""
    row_sums = {word: sum(row.values()) for word, row in table.items()}
    grand = sum(row_sums.values())
    weighted: Table = {}
    for word, row in table.items():
        out = {}
        for other, value in row.items():
            pmi = math.log((value * grand) / (row_sums[word] * row_sums[other]))
            if pmi > 0:
                out[other] = pmi
        weighted[word] = out
    return weighted


def row_cosine(left: Dict[str, float], right: Dict[str, float]) -> float:
    """Cosine similarity of two sparse rows; 0.0 when either row is empty."""
    dot = sum(value * right.get(key, 0.0) for key, value in left.items())
    norm = math.sqrt(sum(v * v for v in left.values())) * math.sqrt(sum(v * v for v in right.values()))
    return dot / norm if norm else 0.0


def closest_terms(table: Table, word: str, k: int = 5) -> List[Tuple[str, float]]:
    """The k words whose rows are most similar to `word`'s row, best first, ties alphabetical."""
    if word not in table:
        return []
    scored = [(other, row_cosine(table[word], row)) for other, row in table.items() if other != word]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:k]


def usage_drift(before: Table, after: Table, word: str) -> float:
    """1 - cosine between a word's rows in two snapshots; 1.0 if it is missing from either."""
    if word not in before or word not in after:
        return 1.0
    return 1.0 - row_cosine(before[word], after[word])
