"""Window-based co-occurrence counting and the pair-count text format."""

from collections import Counter
from typing import Iterable, Iterator, Sequence


def window_pairs(sentences: Iterable[Sequence[str]], window: int = 2) -> Counter:
    """Count (word, context) pairs for every context at most `window` tokens away, in both directions."""
    if window < 1:
        raise ValueError("window must be at least 1")
    counts: Counter = Counter()
    for tokens in sentences:
        for i, word in enumerate(tokens):
            lo, hi = max(0, i - window), min(len(tokens), i + window + 1)
            for j in range(lo, hi):
                if j != i:
                    counts[word, tokens[j]] += 1
    return counts


def to_count_lines(counts: Counter) -> Iterator[str]:
    """Render pair counts as "word<TAB>context<TAB>count" lines, most frequent first."""
    for (word, context), n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        yield f"{word}\t{context}\t{n}\n"
