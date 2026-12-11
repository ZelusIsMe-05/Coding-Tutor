"""Suffix rules for English inflections.

A rule is a plain tuple ``(tag, suffix, replacement, cost)``: strip ``suffix``
from the word and append ``replacement`` to get a lemma for an inflection
tagged ``tag``. Lower costs mark more trustworthy rules.
"""

from typing import Optional, Tuple

Rule = Tuple[str, str, str, int]

MIN_STEM = 2

RULES: Tuple[Rule, ...] = (
    ("NNS", "ies", "y", 1),    # cities -> city
    ("NNS", "es", "", 2),      # boxes -> box
    ("NNS", "s", "", 3),       # cats -> cat
    ("VBZ", "s", "", 4),       # walks -> walk
    ("VBD", "ied", "y", 1),    # carried -> carry
    ("VBD", "ed", "e", 2),     # baked -> bake
    ("VBD", "ed", "", 3),      # walked -> walk, stopped -> stopp
    ("VBG", "ying", "ie", 1),  # lying -> lie
    ("VBG", "ing", "e", 2),    # making -> make
    ("VBG", "ing", "", 3),     # walking -> walk, running -> runn
    ("JJR", "ier", "y", 1),    # happier -> happy
    ("JJR", "er", "", 3),      # taller -> tall, bigger -> bigg
)


def apply_rule(rule: Rule, word: str) -> Optional[str]:
    """Apply a ``(tag, suffix, replacement, cost)`` rule to a lower-case word.

    Returns the candidate lemma, or None if the word does not end with the
    suffix or fewer than two letters would remain once it is stripped.
    """
    _tag, suffix, replacement, _cost = rule
    if not word.endswith(suffix):
        return None
    stem = word[: len(word) - len(suffix)]
    if len(stem) < MIN_STEM:
        return None
    return stem + replacement


def rules_for(tag: str) -> Tuple[Rule, ...]:
    """All rules producing the given tag, in table order."""
    return tuple(rule for rule in RULES if rule[0] == tag)
