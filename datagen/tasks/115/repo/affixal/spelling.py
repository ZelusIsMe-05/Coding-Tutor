"""Spelling rules for attaching suffixes to English stems.

The rules are purely orthographic. affixal never sees pronunciation, so a rule that
depends on stress is reported to the caller instead of being guessed.
"""

from dataclasses import dataclass, field
from functools import lru_cache, partial, reduce
from typing import Dict, Iterable, List, Optional

from affixal.phonology import cv_pattern, syllable_count

_SIBILANT_ENDINGS = ("s", "x", "z", "ch", "sh")
_STRESS_FINAL = frozenset({
    "admit", "begin", "commit", "control", "occur", "omit", "permit",
    "prefer", "refer", "regret", "submit", "transfer",
})


class MorphologyError(ValueError):
    """Base class for the errors raised by affixal."""


class AmbiguousStressError(MorphologyError):
    """Raised when a spelling rule depends on stress, which affixal cannot see.

    Built from the stem and the suffix, which are kept as attributes.
    """

    def __init__(self, stem: str, suffix: str) -> None:
        super().__init__(f"doubling the last consonant of {stem!r} before -{suffix} depends on stress")
        self.stem = stem
        self.suffix = suffix


class UnknownFormError(MorphologyError):
    """Raised when an inflection table is asked for a slot it does not define."""


def plural(noun: str) -> str:
    """Regular plural: -es after sibilants, -ies after a vowel-like final y, -s otherwise."""
    noun = noun.lower()
    if noun.endswith(_SIBILANT_ENDINGS):
        return noun + "es"
    if noun.endswith("y") and cv_pattern(noun)[-1] == "V":
        return noun[:-1] + "ies"
    return noun + "s"


def takes_synthetic_degree(adjective: str) -> bool:
    """True when an adjective forms -er/-est itself: one syllable, or two ending in y."""
    adjective = adjective.lower()
    count = syllable_count(adjective)
    return count == 1 or (count == 2 and adjective.endswith("y"))


@lru_cache(maxsize=4096)
def attach_suffix(stem: str, suffix: str) -> str:
    """
    Joins a stem and a suffix, applying the package's spelling rules. Both parts are lower-cased and leading hyphens on the suffix are ignored; an empty stem or suffix raises ValueError. Letters are classed as vowels or consonants exactly as everywhere else in the package (this is not decided by the letter alone), and a suffix counts as vowel-initial when it starts with a, e, i, o, u or y. The first rule that applies wins: a final e that follows a consonant is dropped before a vowel-initial suffix; a final y that counts as a vowel becomes i unless the suffix starts with i; before a vowel-initial suffix, a stem ending consonant-vowel-consonant gets its last letter doubled, unless that letter is w, x or y. Doubling is only decided for stems with a single vowel group; for longer stems it depends on stress, so the package's dedicated stress error is raised instead of guessing. When no rule applies the suffix is simply appended.

    Input-Output Arguments
    :param stem: str. The stem or lemma, for example "stop" or "Happy".
    :param suffix: str. The suffix to attach, with or without a leading hyphen, for example "-ing".
    :return: str. The lower-cased word with the suffix attached.
    """
    stem = stem.lower()
    suffix = suffix.lower().lstrip("-")
    if not stem or not suffix:
        raise ValueError("stem and suffix must both be non-empty")
    pattern = cv_pattern(stem)
    vowel_initial = suffix[0] in "aeiouy"
    if vowel_initial and stem.endswith("e") and pattern.endswith("CV"):
        return stem[:-1] + suffix
    if stem.endswith("y") and pattern.endswith("V") and not suffix.startswith("i"):
        return stem[:-1] + "i" + suffix
    if vowel_initial and pattern.endswith("CVC") and stem[-1] not in "wxy":
        vowel_groups = [run for run in pattern.split("C") if run]
        if len(vowel_groups) > 1:
            raise AmbiguousStressError(stem, suffix)
        return stem + stem[-1] + suffix
    return stem + suffix


progressive = partial(attach_suffix, suffix="ing")
past_regular = partial(attach_suffix, suffix="ed")
agentive = partial(attach_suffix, suffix="er")


def derive(stem: str, suffixes: Iterable[str]) -> str:
    """Attach several suffixes left to right, e.g. derive('hope', ['ful', 'ness'])."""
    return reduce(attach_suffix, suffixes, stem)


def stressed_attach(stem: str, suffix: str, stress_final: Iterable[str] = _STRESS_FINAL) -> str:
    """Like attach_suffix, but settles stress questions with a list of stress-final stems."""
    try:
        return attach_suffix(stem, suffix)
    except AmbiguousStressError as err:
        if err.stem in set(stress_final):
            return err.stem + err.stem[-1] + err.suffix
        return err.stem + err.suffix


def adverb(adjective: str) -> str:
    """Regular -ly adverb: gentle -> gently, basic -> basically, happy -> happily."""
    adjective = adjective.lower()
    if adjective.endswith("le") and cv_pattern(adjective).endswith("CCV"):
        return adjective[:-1] + "y"
    if adjective.endswith("ic"):
        return adjective + "ally"
    return attach_suffix(adjective, "ly")


@dataclass
class VerbTable:
    """Regular inflection table of an English verb, indexed by slot name."""

    lemma: str
    forms: Dict[str, str] = field(default_factory=dict)

    def __getitem__(self, slot: str) -> str:
        try:
            return self.forms[slot]
        except KeyError:
            raise UnknownFormError(f"{self.lemma!r} has no {slot!r} form") from None

    def slots(self) -> List[str]:
        """Slot names in insertion order."""
        return list(self.forms)


def verb_table(lemma: str, irregular: Optional[Dict[str, str]] = None) -> VerbTable:
    """Build the base, 3sg, past and ing forms; `irregular` overrides individual slots."""
    lemma = lemma.lower()
    forms = {
        "base": lemma,
        "3sg": plural(lemma),
        "past": stressed_attach(lemma, "ed"),
        "ing": stressed_attach(lemma, "ing"),
    }
    forms.update(irregular or {})
    return VerbTable(lemma, forms)


def candidate_stems(word: str, suffix: str) -> List[str]:
    """Stems that attach_suffix would turn into `word` with `suffix`, shortest first."""
    word, suffix = word.lower(), suffix.lower().lstrip("-")
    if not suffix or not word.endswith(suffix) or len(word) <= len(suffix):
        return []
    base = word[: -len(suffix)]
    guesses = {base, base + "e"}
    if base.endswith("i"):
        guesses.add(base[:-1] + "y")
    if len(base) > 1 and base[-1] == base[-2]:
        guesses.add(base[:-1])
    found = []
    for guess in sorted(guesses, key=lambda g: (len(g), g)):
        try:
            if attach_suffix(guess, suffix) == word:
                found.append(guess)
        except AmbiguousStressError:
            continue
    return found
