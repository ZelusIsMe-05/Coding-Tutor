"""Suffix-detachment rules that propose lemmas for inflected words."""

from typing import ClassVar, Dict, Iterator, List, Set, Tuple

Rule = Tuple[str, str]


class SuffixRules:
    """Registry of (suffix, replacement) rules per part of speech, tried in registration order."""

    MIN_STEM: ClassVar[int] = 2
    _rules: ClassVar[Dict[str, List[Rule]]] = {}
    _aliases: ClassVar[Dict[str, str]] = {
        "n": "noun",
        "v": "verb",
        "a": "adj",
        "j": "adj",
        "adjective": "adj",
    }

    @classmethod
    def register(cls, pos: str, *rules: Rule) -> None:
        """Append rules for a part of speech; rules registered later have lower priority."""
        cls._rules.setdefault(pos, []).extend(rules)

    @classmethod
    def resolve_pos(cls, pos: str) -> str:
        """Map a part-of-speech name or short name, in any case, to its key; KeyError if unknown."""
        key = pos.strip().lower()
        key = cls._aliases.get(key, key)
        if key not in cls._rules:
            raise KeyError(f"no suffix rules for part of speech {pos!r}")
        return key

    @staticmethod
    def undouble(stem: str) -> str:
        """Drop the last letter of a stem ending in a doubled consonant other than l, s or z."""
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "aeioulsz":
            return stem[:-1]
        return stem

    @classmethod
    def candidates(cls, word: str, pos: str) -> Iterator[str]:
        """Yield the lemmas the rules of `pos` propose for `word`, in priority order and without repeats.

        A rule applies when it leaves a stem of at least MIN_STEM letters; when a rule
        removes a suffix without replacement, the undoubled stem is proposed right after.
        """
        seen: Set[str] = set()
        for suffix, replacement in cls._rules[cls.resolve_pos(pos)]:
            if not word.endswith(suffix) or len(word) - len(suffix) < cls.MIN_STEM:
                continue
            stem = word[: len(word) - len(suffix)]
            proposals = [stem + replacement]
            if not replacement:
                proposals.append(cls.undouble(stem))
            for candidate in proposals:
                if candidate not in seen:
                    seen.add(candidate)
                    yield candidate

    @classmethod
    def parts_of_speech(cls) -> List[str]:
        """The registered part-of-speech keys, sorted."""
        return sorted(cls._rules)


SuffixRules.register(
    "noun",
    ("ies", "y"), ("ches", "ch"), ("shes", "sh"), ("sses", "ss"), ("xes", "x"),
    ("zes", "z"), ("men", "man"), ("ves", "f"), ("ves", "fe"), ("s", ""),
)
SuffixRules.register(
    "verb",
    ("ies", "y"), ("es", "e"), ("es", ""), ("s", ""), ("ied", "y"),
    ("ed", "e"), ("ed", ""), ("ying", "ie"), ("ing", "e"), ("ing", ""),
)
SuffixRules.register(
    "adj",
    ("ier", "y"), ("iest", "y"), ("er", "e"), ("er", ""), ("est", "e"), ("est", ""),
)
