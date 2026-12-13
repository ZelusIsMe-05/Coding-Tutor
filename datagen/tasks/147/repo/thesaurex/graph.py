"""Recursive exploration of word relatedness over dense word vectors."""

import math
from typing import Dict, FrozenSet, List, Mapping, Sequence, Tuple

from thesaurex.lexicon import fold_word
from thesaurex.units import similarity_points

MAX_DEPTH = 3


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors; 0.0 when either vector is all zeros."""
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class RelatednessGraph:
    """Word vectors keyed by folded word, browsed with a fixed branching factor."""

    def __init__(self, vectors: Mapping[str, Sequence[float]], fanout: int = 3) -> None:
        if fanout < 1:
            raise ValueError("fanout must be at least 1")
        self._vectors = {fold_word(word): tuple(vec) for word, vec in vectors.items()}
        self._fanout = fanout

    def __contains__(self, word: str) -> bool:
        return fold_word(word) in self._vectors

    def neighbours(self, word: str) -> List[Tuple[str, float]]:
        """Every other word with its cosine to `word`, most similar first, ties alphabetical.

        Raises KeyError if the word is not in the vocabulary.
        """
        key = fold_word(word)
        if key not in self._vectors:
            raise KeyError(word)
        query = self._vectors[key]
        scored = [(other, cosine(query, vec)) for other, vec in self._vectors.items() if other != key]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored

    def expand_related(self, word: str, depth: int = 2, min_points: int = 60) -> Dict[str, dict]:
        """
        Builds a tree of related words around a root word. The children of a word are its most similar words, best first, that are not already on the path from the root to that word and whose similarity, expressed in the project's similarity points, is at least min_points; each word gets at most the graph's branching factor of children. Children are expanded the same way until the tree is depth levels deep. The same word may appear in different branches. The root is looked up the same way as the vocabulary keys and is not part of the result. Raises ValueError unless depth is between 1 and the project's maximum expansion depth, and KeyError if the root word is unknown.

        Input-Output Arguments
        :param self: RelatednessGraph. The graph that holds the word vectors and the branching factor.
        :param word: str. The root word or phrase.
        :param depth: int, optional. How many levels of related words to build below the root. Defaults to 2.
        :param min_points: int, optional. The minimum similarity, in similarity points, for a word to become a child. Defaults to 60.
        :return: Dict[str, dict]. Maps each child of the root, in vocabulary-key form, to its own subtree; words on the last level map to empty dicts. Children appear in order of decreasing similarity.
        """
        if not 1 <= depth <= MAX_DEPTH:
            raise ValueError(f"depth must be between 1 and {MAX_DEPTH}")
        root = fold_word(word)

        def grow(current: str, remaining: int, path: FrozenSet[str]) -> Dict[str, dict]:
            branch: Dict[str, dict] = {}
            for other, cos in self.neighbours(current):
                if len(branch) == self._fanout or similarity_points(cos) < min_points:
                    break
                if other in path:
                    continue
                branch[other] = grow(other, remaining - 1, path | {other}) if remaining > 1 else {}
            return branch

        return grow(root, depth, frozenset({root}))

    def __len__(self) -> int:
        return len(self._vectors)


def tree_words(tree: Mapping[str, Mapping]) -> List[str]:
    """All words of a relatedness tree in depth-first order, duplicates kept."""
    words: List[str] = []
    for word, subtree in tree.items():
        words.append(word)
        words.extend(tree_words(subtree))
    return words
