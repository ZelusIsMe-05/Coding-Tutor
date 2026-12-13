"""Divisive clustering of words into a binary tree of distributional classes.

Vectors are sparse mappings from context features to positive weights
(usually PPMI scores, see orrery.measures). A tree is made of nested tuples:
a leaf is a tuple of words, an inner node is a pair of subtrees.
"""

from typing import List, Mapping, Sequence, Tuple

from orrery.measures import lin_similarity

Vector = Mapping[str, float]
Vectors = Mapping[str, Vector]


def _mass(vector: Vector) -> float:
    """Total positive weight of a vector."""
    return sum(w for w in vector.values() if w > 0)


def _pick_poles(words: Sequence[str], vectors: Vectors) -> Tuple[str, str]:
    """Seed words for splitting a group: the heaviest word first (ties alphabetical),
    then the word least Lin-similar to it (ties alphabetical)."""
    heaviest = min(words, key=lambda w: (-_mass(vectors[w]), w))
    rest = [w for w in words if w != heaviest]
    farthest = min(rest, key=lambda w: (lin_similarity(vectors[heaviest], vectors[w]), w))
    return heaviest, farthest


def is_leaf(node: tuple) -> bool:
    """A leaf holds words (strings); an inner node holds two subtrees."""
    return all(isinstance(item, str) for item in node)


def bisect_words(vectors: Vectors, max_leaf: int = 3) -> tuple:
    """
    Groups words into a binary tree by divisive clustering. A group with more than max_leaf words is split in two: each half is seeded with one of the two pole words that this module picks for the group, and every other word joins the pole it is more similar to under the package's distributional similarity measure (ties go to the first pole). Both halves are split again in the same way until every group has at most max_leaf words. A leaf is a tuple of words in alphabetical order; an inner node is a pair (first pole's half, second pole's half). An empty vocabulary gives an empty tuple. Raises ValueError if max_leaf is smaller than 1.

    Input-Output Arguments
    :param vectors: Mapping[str, Mapping[str, float]]. Sparse context vectors of the words to cluster, mapping each word to its feature weights.
    :param max_leaf: int, optional. The largest number of words a leaf may hold. Defaults to 3.
    :return: tuple. The cluster tree as nested tuples.
    """
    if max_leaf < 1:
        raise ValueError("max_leaf must be at least 1")

    def split(pool):
        if len(pool) <= max_leaf:
            return tuple(pool)
        first, second = _pick_poles(pool, vectors)
        near_first, near_second = [first], [second]
        for word in pool:
            if word == first or word == second:
                continue
            to_first = lin_similarity(vectors[word], vectors[first])
            to_second = lin_similarity(vectors[word], vectors[second])
            (near_first if to_first >= to_second else near_second).append(word)
        return split(sorted(near_first)), split(sorted(near_second))

    return split(sorted(vectors))


def leaves(tree: tuple) -> List[tuple]:
    """All leaves of the tree, from left to right."""
    if is_leaf(tree):
        return [tree]
    return [leaf for child in tree for leaf in leaves(child)]


def path_to(tree: tuple, word: str) -> str:
    """Bit string of branch choices ('0' first half, '1' second half) that leads to word's leaf.

    Raises KeyError when the word is not in the tree.
    """
    if is_leaf(tree):
        if word in tree:
            return ""
        raise KeyError(word)
    for bit, child in zip("01", tree):
        try:
            return bit + path_to(child, word)
        except KeyError:
            continue
    raise KeyError(word)


def word_classes(tree: tuple, depth: int) -> dict:
    """Map every word to the first depth bits of its path, i.e. its class at that depth."""
    return {word: path_to(tree, word)[:depth] for leaf in leaves(tree) for word in leaf}


def render(tree: tuple, indent: int = 0) -> str:
    """Indented drawing of the tree, one leaf per line."""
    if is_leaf(tree):
        return "  " * indent + " ".join(tree)
    return "\n".join(render(child, indent + 1) for child in tree)
