"""Validation of decoded lexicon entries."""

from typing import Mapping

from conjugo.paradigms import PARADIGMS, SLOTS


class LexiconError(ValueError):
    """A lexicon entry that cannot be compiled; `code` is stable across releases."""

    def __init__(self, code: str, line: int, detail: str) -> None:
        super().__init__(f"{code} line {line}: {detail}")
        self.code = code
        self.line = line
        self.detail = detail


def validate_entry(entry: object, line: int, seen: Mapping[str, int]) -> None:
    """Raise LexiconError for the first problem in a decoded entry read from a 1-based line.

    An entry is an object with a 'lemma', a conjugation 'class' (a PARADIGMS key), an optional
    stressed 'stem' and an optional 'irregular' mapping of slot -> form. Codes: LX01 not an
    object, LX02 no lemma, LX03 unknown class, LX04 lemma lacks the class ending, LX05 bad stem,
    LX06 unknown irregular slot, LX07 lemma already in `seen`, which maps each accepted lemma
    to the line that defined it (the caller keeps it up to date).
    """
    if not isinstance(entry, dict):
        raise LexiconError("LX01", line, "entry must be a JSON object")
    lemma = entry.get("lemma")
    if not isinstance(lemma, str) or not lemma:
        raise LexiconError("LX02", line, "entry has no lemma")
    verb_class = entry.get("class")
    if not isinstance(verb_class, str) or verb_class not in PARADIGMS:
        raise LexiconError("LX03", line, f"unknown class {verb_class!r}")
    ending = PARADIGMS[verb_class].ending
    if not lemma.endswith(ending) or lemma == ending:
        raise LexiconError("LX04", line, f"{lemma!r} does not end in -{ending}")
    stem = entry.get("stem")
    if stem is not None and (not isinstance(stem, str) or not stem):
        raise LexiconError("LX05", line, "stem must be a non-empty string")
    irregular = entry.get("irregular", {})
    if not isinstance(irregular, dict) or any(slot not in SLOTS for slot in irregular):
        raise LexiconError("LX06", line, "irregular forms must use known slots")
    if lemma in seen:
        raise LexiconError("LX07", line, f"{lemma!r} already defined on line {seen[lemma]}")
