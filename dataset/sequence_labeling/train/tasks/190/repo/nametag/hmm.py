"""Count statistics for an n-gram HMM tagger: tag histories, emissions and smoothed probabilities."""

from collections import Counter, defaultdict, deque
from typing import Dict, Iterable, List, Sequence, Tuple, Union

from nametag.tagsets import lookup_tagset

# Boundary symbols, following the Collins-style notation used in the training scripts.
START = "*"
STOP = "STOP"

Token = Union[Tuple[str, str], str]
History = Tuple[str, ...]


def _split_token(token: Token) -> Tuple[str, str]:
    """Return (word, tag) for a (word, tag) pair or a 'word/TAG' string split on its last slash."""
    if isinstance(token, str):
        word, sep, tag = token.rpartition("/")
        if not sep or not word or not tag:
            raise ValueError(f"token {token!r} is not of the form 'word/TAG'")
        return word, tag
    word, tag = token
    return word, tag


def _sentence_tags(sentence: Sequence[Token]) -> List[str]:
    """Tags of one sentence, in order; tokens may be pairs or 'word/TAG' strings."""
    return [_split_token(token)[1] for token in sentence]


def emission_counts(tagged_sentences: Iterable[Sequence[Token]],
                    tagset: str = "ud") -> Dict[str, Counter]:
    """Map each coarse tag to a Counter of the lower-cased words emitted with it."""
    scheme = lookup_tagset(tagset)
    emissions: Dict[str, Counter] = defaultdict(Counter)
    for sentence in tagged_sentences:
        for token in sentence:
            word, tag = _split_token(token)
            emissions[scheme.coarsen(tag)][word.lower()] += 1
    return dict(emissions)


def history_counts(tagged_sentences: Iterable[Sequence[Token]], order: int = 2,
                   tagset: str = "ud") -> Counter:
    """
    Counts tag transitions for an n-gram HMM tagger. Every tag is first collapsed onto the coarse tags of the requested tagset, which is looked up by name or alias in the package's tagset registry; an unknown tagset name raises that registry's error. Each sentence is padded at its start with the package's start symbol so that every history holds exactly order - 1 tags, and the package's stop symbol is counted as the transition after the last tag. Sentences may mix (word, tag) pairs and "word/TAG" strings. Empty sentences contribute nothing.

    Input-Output Arguments
    :param tagged_sentences: Iterable[Sequence[Token]]. The training sentences, each a sequence of (word, tag) pairs or "word/TAG" strings.
    :param order: int, optional. The n-gram order of the transitions: 2 counts tag bigrams, 3 tag trigrams. Must be at least 1, otherwise ValueError is raised. Defaults to 2.
    :param tagset: str, optional. Name or alias of the tagset the input tags belong to. Defaults to "ud".
    :return: Counter. Maps (history, tag) pairs, where history is a tuple of the previous order - 1 coarse tags, to how often the tag followed that history.
    """
    if order < 1:
        raise ValueError("order must be at least 1")
    scheme = lookup_tagset(tagset)
    counts: Counter = Counter()
    for sentence in tagged_sentences:
        tags = [scheme.coarsen(tag) for tag in _sentence_tags(sentence)]
        if not tags:
            continue
        history = deque([START] * (order - 1), maxlen=order - 1)
        for tag in tags + [STOP]:
            counts[(tuple(history), tag)] += 1
            history.append(tag)
    return counts


def history_totals(counts: Counter) -> Counter:
    """How often each history occurs, summed over the tags that follow it."""
    totals: Counter = Counter()
    for (history, _tag), n in counts.items():
        totals[history] += n
    return totals


def transition_probability(counts: Counter, history: History, tag: str,
                           n_tags: int, alpha: float = 0.1) -> float:
    """Additive-smoothed P(tag | history); `n_tags` is the number of possible next tags."""
    if n_tags <= 0:
        raise ValueError("n_tags must be positive")
    seen = sum(n for (h, _t), n in counts.items() if h == history)
    return (counts[(history, tag)] + alpha) / (seen + alpha * n_tags)


def likely_successors(counts: Counter, history: History, k: int = 3) -> List[Tuple[str, int]]:
    """The k tags most often seen after `history`, most frequent first, ties alphabetical."""
    options = [(tag, n) for (h, tag), n in counts.items() if h == history]
    options.sort(key=lambda item: (-item[1], item[0]))
    return options[:k]
