"""Word-similarity benchmarks: how closely a space's cosines track human similarity ratings."""

import math
from contextlib import contextmanager
from typing import Iterable, Iterator, List, Mapping, Sequence, Tuple

from gauger.space import WordSpace

RatedPair = Tuple[str, str, float]


def read_pairs(lines: Iterable[str]) -> List[RatedPair]:
    """Parse 'word<TAB>word<TAB>rating' lines, skipping blanks and '#' comments; words are lower-cased."""
    pairs = []
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError(f"line {number}: expected three tab-separated fields")
        pairs.append((fields[0].lower(), fields[1].lower(), float(fields[2])))
    return pairs


def _average_ranks(values: Sequence[float]) -> List[float]:
    """1-based ranks of the values in ascending order; tied values share the mean of their ranks."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman's rho as the Pearson correlation of average ranks; 0.0 for fewer than two items or a constant side."""
    if len(xs) < 2:
        return 0.0
    rx, ry = _average_ranks(xs), _average_ranks(ys)
    mean = (len(xs) + 1) / 2
    covariance = sum((a - mean) * (b - mean) for a, b in zip(rx, ry))
    spread = sum((a - mean) ** 2 for a in rx) * sum((b - mean) ** 2 for b in ry)
    return covariance / math.sqrt(spread) if spread else 0.0


@contextmanager
def evaluation_mode(space: WordSpace) -> Iterator[WordSpace]:
    """Stop the space from recording lookups while a benchmark runs, then restore its previous setting."""
    previous = space.recording
    space.recording = False
    try:
        yield space
    finally:
        space.recording = previous


def judge_similarity(space: WordSpace, pairs: Sequence[RatedPair], min_coverage: float = 0.5) -> Tuple[float, float]:
    """
    Scores a word space on a word-similarity benchmark. Every pair whose two words both have vectors in the space is covered: it contributes its human rating and the space's cosine similarity for the two words. Pairs with an unknown word are skipped. The result is the Spearman rank correlation between the ratings and the similarities of the covered pairs (0.0 when the correlation is undefined), together with the coverage, the fraction of all pairs that were covered. Running a benchmark must not disturb the space's lookup statistics: nothing looked up or missed during the run is counted, and afterwards the space records lookups exactly when it did before the call, also when an error is raised. Raises ValueError if pairs is empty or if the coverage is below min_coverage.

    Input-Output Arguments
    :param space: WordSpace. The word space to evaluate.
    :param pairs: Sequence[Tuple[str, str, float]]. The benchmark as (word, word, human rating) triples.
    :param min_coverage: float, optional. The smallest acceptable fraction of covered pairs. Defaults to 0.5.
    :return: Tuple[float, float]. The Spearman correlation and the coverage.
    """
    if not pairs:
        raise ValueError("the benchmark has no pairs")
    ratings = []
    similarities = []
    with evaluation_mode(space):
        for left, right, rating in pairs:
            try:
                similarity = space.cosine(left, right)
            except KeyError:
                continue
            ratings.append(rating)
            similarities.append(similarity)
    coverage = len(ratings) / len(pairs)
    if coverage < min_coverage:
        raise ValueError(f"only {coverage:.0%} of the benchmark pairs are covered")
    return _spearman(ratings, similarities), coverage


def compare_spaces(spaces: Mapping[str, WordSpace], pairs: Sequence[RatedPair],
                   min_coverage: float = 0.5) -> List[Tuple[str, float]]:
    """Rank named spaces by their benchmark correlation, best first; ties keep alphabetical order."""
    results = [(name, judge_similarity(space, pairs, min_coverage)[0]) for name, space in sorted(spaces.items())]
    return sorted(results, key=lambda item: -item[1])
