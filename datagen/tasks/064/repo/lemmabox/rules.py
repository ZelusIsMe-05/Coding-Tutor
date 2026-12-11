"""Suffix rewrite rules used by the lemmatizer, grouped by part of speech.

Each rule is (suffix, replacement, cost). A rule may fire when a form ends with the
suffix and keeps at least one character of stem. Every rule shortens the form, so
chains of rewrites always terminate.
"""

from typing import Dict, List, Tuple

Rule = Tuple[str, str, int]

# Undo the consonant doubling left behind by -ed, -ing, -er and -est ("stopp" -> "stop").
UNDOUBLE: List[Rule] = [(c + c, c, 1) for c in "bdgmnprt"]

SUFFIX_RULES: Dict[str, List[Rule]] = {
    "noun": [
        ("ies", "y", 1),
        ("ves", "f", 1),
        ("es", "", 1),
        ("s", "", 1),
    ],
    "verb": [
        ("ies", "y", 1),
        ("ied", "y", 1),
        ("ing", "", 1),
        ("ing", "e", 2),
        ("ed", "", 1),
        ("d", "", 1),
        ("es", "", 2),
        ("s", "", 1),
    ] + UNDOUBLE,
    "adj": [
        ("iest", "y", 1),
        ("ier", "y", 1),
        ("est", "", 1),
        ("er", "", 1),
        ("st", "", 2),
        ("r", "", 2),
    ] + UNDOUBLE,
}


def _check(table: Dict[str, List[Rule]]) -> None:
    """Fail fast if a rule would not shorten the form; the lemma search relies on it."""
    for pos, rules in table.items():
        for suffix, replacement, cost in rules:
            if len(replacement) >= len(suffix) or cost < 1:
                raise ValueError(f"bad {pos} rule {suffix!r} -> {replacement!r}")


_check(SUFFIX_RULES)
