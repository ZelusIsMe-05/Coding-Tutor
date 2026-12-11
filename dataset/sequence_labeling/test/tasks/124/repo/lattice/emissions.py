"""Emission probabilities P(form | tag) for the HMM tagger."""

import math
import re
from collections import Counter
from itertools import chain, groupby, islice
from operator import itemgetter
from typing import Dict, Iterable, List, Sequence, Tuple

TaggedSentence = Sequence[Tuple[str, str]]
EmissionTable = Dict[str, Dict[str, float]]

RARE_FORM = "_RARE_"
NUMBER_FORM = "_NUM_"
_NUMERIC = re.compile(r"^[+-]?\d[\d,.:/]*$")


def fold_form(word: str) -> str:
    """Fold a surface word to the key used in emission tables.

    A word with an inner hyphen keeps only the part after its last hyphen; numbers such
    as "1,000" or "3.5" become "_NUM_"; all-capital words of two or more characters
    (acronyms) keep their case; everything else is lower-cased.
    """
    if "-" in word[1:-1]:
        word = word.rsplit("-", 1)[1]
    if _NUMERIC.match(word):
        return NUMBER_FORM
    if len(word) >= 2 and word.isupper():
        return word
    return word.lower()


def parse_tagged_line(line: str, sep: str = "_") -> List[Tuple[str, str]]:
    """Parse "word_TAG word_TAG ..." into (word, tag) pairs, splitting at the last separator."""
    pairs = []
    for item in line.split():
        word, _, tag = item.rpartition(sep)
        if not word or not tag:
            raise ValueError(f"malformed tagged token {item!r}")
        pairs.append((word, tag))
    return pairs


def estimate_emissions(sentences: Iterable[TaggedSentence], min_count: int = 2) -> EmissionTable:
    """
    Estimates maximum-likelihood emission probabilities P(form | tag) from tagged sentences. Every word is first folded to the form the tagger looks words up by. Forms seen fewer than `min_count` times in the whole corpus (counted after folding) are replaced by the project's rare-word placeholder, so the probability mass of rare words is shared at decoding time. Each tag's probabilities are its form counts divided by the number of tokens carrying that tag, so they sum to 1. The outer dictionary lists tags in alphabetical order; an empty corpus gives an empty table.

    Input-Output Arguments
    :param sentences: Iterable[TaggedSentence]. Sentences as sequences of (word, tag) pairs. May be any iterable, including a generator.
    :param min_count: int, optional. The minimum corpus frequency for a form to keep its own entry. Must be at least 1, otherwise ValueError is raised. Defaults to 2.
    :return: EmissionTable. A dictionary from tag to a dictionary from form to probability.
    """
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    pairs = [(fold_form(word), tag) for word, tag in chain.from_iterable(sentences)]
    frequency = Counter(form for form, _ in pairs)
    pairs = [(form if frequency[form] >= min_count else RARE_FORM, tag) for form, tag in pairs]
    table = {}
    for tag, group in groupby(sorted(pairs, key=itemgetter(1)), key=itemgetter(1)):
        forms = Counter(form for form, _ in group)
        total = sum(forms.values())
        table[tag] = {form: count / total for form, count in forms.items()}
    return table


def emission_logprob(table: EmissionTable, tag: str, word: str) -> float:
    """Natural-log P(word | tag); forms never seen with any tag back off to the rare placeholder."""
    known = set(chain.from_iterable(table.values()))
    form = fold_form(word)
    if form not in known:
        form = RARE_FORM
    probability = table.get(tag, {}).get(form, 0.0)
    return math.log(probability) if probability > 0 else float("-inf")


def likeliest_tags(table: EmissionTable, word: str, k: int = 3) -> List[Tuple[str, float]]:
    """The k tags that emit the word with the highest probability, best first."""
    scored = sorted(((tag, math.exp(emission_logprob(table, tag, word))) for tag in table),
                    key=lambda pair: (-pair[1], pair[0]))
    return list(islice((pair for pair in scored if pair[1] > 0), k))


def tag_ambiguity(sentences: Iterable[TaggedSentence]) -> Dict[str, List[str]]:
    """Folded forms that occur with more than one tag, mapped to their sorted tags."""
    seen = sorted({(fold_form(word), tag) for word, tag in chain.from_iterable(sentences)})
    ambiguous = {}
    for form, group in groupby(seen, key=itemgetter(0)):
        tags = [tag for _, tag in group]
        if len(tags) > 1:
            ambiguous[form] = tags
    return ambiguous
