"""Generation of noun case tables from dictionary headwords."""

from __future__ import annotations

from typing import Dict, Iterator, List, NamedTuple, Optional

from declina.endings import ENDINGS, oblique_stem
from declina.headwords import parse_headword

_VOWELS = frozenset("aeiouy")

_CASE_LABELS = {
    "nom": "Nominative",
    "voc": "Vocative",
    "acc": "Accusative",
    "gen": "Genitive",
    "dat": "Dative",
    "abl": "Ablative",
}


class Cell(NamedTuple):
    """One cell of a case table: case code, number code ('sg' or 'pl') and the word form."""

    case: str
    number: str
    form: str


def _syllables(word: str) -> int:
    """Count syllables as runs of consecutive vowels, so diphthongs such as 'ae' count once."""
    count, previous_vowel = 0, False
    for ch in word.lower():
        vowel = ch in _VOWELS
        if vowel and not previous_vowel:
            count += 1
        previous_vowel = vowel
    return count


def _is_i_stem(lemma: str, stem: str) -> bool:
    """Third-declension i-stem test: the nominative has as many syllables as the
    genitive (stem + 'is'), or the stem ends in two consonants."""
    if _syllables(lemma) == _syllables(stem + "is"):
        return True
    return len(stem) >= 2 and stem[-1] not in _VOWELS and stem[-2] not in _VOWELS


def _neuter_form(case: str, number: str, lemma: str, stem: str) -> Optional[str]:
    """Neuter override for nominative, vocative and accusative cells: the lemma in the
    singular and stem + 'a' in the plural. Returns None for every other cell."""
    if case not in ("nom", "voc", "acc"):
        return None
    return lemma if number == "sg" else stem + "a"


def decline(headword: str, number: Optional[str] = None) -> Iterator[Cell]:
    """
    Generates the case table of a noun from its dictionary headword, lazily and one cell at a time, in the order of the project's declension tables. The headword gives the nominative singular, the genitive singular (possibly abbreviated), the gender and the declension class, for example 'rex, regis m 3'. The nominative singular is the headword's own form; the other cells are built on the stem shown by the genitive, with the endings of the noun's class. Neuter nouns repeat the nominative singular in the vocative and accusative singular, and share one plural form ending in -a for the nominative, vocative and accusative. Third-declension nouns that count as i-stems under the project's rule insert an i before the genitive plural ending (urbium, not urbum). When number is given, only the cells of that number are generated, still in table order.

    Input-Output Arguments
    :param headword: str. A dictionary line such as 'puella, -ae f 1' or 'rex, regis m 3'.
    :param number: str, optional. 'sg' or 'pl' to generate only the singular or only the plural cells. Defaults to None (both).
    :return: Iterator[Cell]. The table cells, each holding its case code, its number code and the word form.
    """
    entry = parse_headword(headword)
    lemma, declension = entry["lemma"], entry["class"]
    stem = oblique_stem(entry["genitive"], declension)
    i_stem = declension == "3" and _is_i_stem(lemma, stem)
    for ending, case, row_number in ENDINGS[declension]:
        if number is not None and row_number != number:
            continue
        form = _neuter_form(case, row_number, lemma, stem) if entry["gender"] == "n" else None
        if form is None:
            if ending is None:
                form = lemma
            elif i_stem and case == "gen" and row_number == "pl":
                form = stem + "i" + ending
            else:
                form = stem + ending
        yield Cell(case, row_number, form)


def principal_parts(headword: str) -> str:
    """Return the citation form 'nominative, genitive' with the genitive written in full."""
    forms = {cell.case: cell.form for cell in decline(headword, number="sg")}
    return f"{forms['nom']}, {forms['gen']}"


def form_of(headword: str, case: str, number: str) -> str:
    """Return one form of the noun, e.g. form_of('rex, regis m 3', 'acc', 'pl') -> 'reges'."""
    for cell in decline(headword, number=number):
        if cell.case == case:
            return cell.form
    raise KeyError(f"no {case}/{number} cell for {headword!r}")


def syncretic_groups(headword: str) -> Dict[str, List[Cell]]:
    """Group the cells of the table by form, keeping only forms shared by several cells."""
    groups: Dict[str, List[Cell]] = {}
    for cell in decline(headword):
        groups.setdefault(cell.form, []).append(cell)
    return {form: cells for form, cells in groups.items() if len(cells) > 1}


def render_table(headword: str) -> str:
    """Format the table as aligned text: one line per case, singular then plural column."""
    singular = {cell.case: cell.form for cell in decline(headword, "sg")}
    plural = {cell.case: cell.form for cell in decline(headword, "pl")}
    width = max(len(form) for form in singular.values())
    rows = [f"{label:<11} {singular[code]:<{width}}  {plural[code]}"
            for code, label in _CASE_LABELS.items()]
    return "\n".join(rows)
