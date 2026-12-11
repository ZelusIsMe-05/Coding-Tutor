"""Compile JSON Lines lexicons into present-tense inflection tables."""

import json
from collections import defaultdict
from typing import Dict, List, Mapping, Optional, Tuple

from conjugo.paradigms import PARADIGMS, SLOTS, STRESSED_SLOTS
from conjugo.validation import validate_entry

Table = Dict[str, str]


def stem_of(lemma: str, verb_class: str) -> str:
    """Cut the class's infinitive ending off a lemma ('hablar' -> 'habl')."""
    return lemma[: len(lemma) - len(PARADIGMS[verb_class].ending)]


def conjugate(lemma: str, verb_class: str, stressed_stem: Optional[str] = None,
              irregular: Optional[Mapping[str, str]] = None) -> Table:
    """Present-tense table of a lemma, keyed by slot in SLOTS order.

    A stressed stem, if given, replaces the regular stem in the stressed slots
    (1sg, 2sg, 3sg, 3pl); irregular forms then replace whole forms slot by slot.
    """
    stem = stem_of(lemma, verb_class)
    table: Table = {}
    for slot, suffix in zip(SLOTS, PARADIGMS[verb_class].suffixes):
        base = stressed_stem if stressed_stem and slot in STRESSED_SLOTS else stem
        table[slot] = base + suffix
    for slot, form in (irregular or {}).items():
        table[slot] = form
    return table


def compile_lexicon(document: str, indent: Optional[int] = None) -> str:
    """
    Compiles a Spanish verb lexicon written as JSON Lines into JSON text that maps every lemma to its present-tense table. Blank lines and lines starting with '#' are skipped but still counted, so reported line numbers match the source. Every entry is checked with the project's lexicon validation, which reports the first problem as the project's lexicon error carrying a stable code and the 1-based line number; a lemma that occurs twice is reported at its second occurrence, naming the line that first defined it. Valid entries are conjugated with the project's paradigms, including stressed-stem changes and irregular forms. Lemmas keep their input order, non-ASCII letters are written as-is instead of being escaped, and indent is passed on to the JSON encoder. A line that is not valid JSON raises the decoder's own error. An empty lexicon compiles to an empty JSON object.

    Input-Output Arguments
    :param document: str. The lexicon source, one JSON entry per line.
    :param indent: Optional[int], optional. Indentation used when encoding the result; None writes everything on one line. Defaults to None.
    :return: str. JSON text mapping each lemma to an object from slot name to inflected form.
    """
    tables: Dict[str, Dict[str, str]] = {}
    seen: Dict[str, int] = {}
    for number, line in enumerate(document.splitlines(), start=1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        entry = json.loads(text)
        validate_entry(entry, number, seen)
        lemma = entry["lemma"]
        seen[lemma] = number
        tables[lemma] = conjugate(lemma, entry["class"], entry.get("stem"), entry.get("irregular"))
    return json.dumps(tables, ensure_ascii=False, indent=indent)


def load_tables(compiled: str) -> Dict[str, Table]:
    """Decode the output of compile_lexicon back into tables."""
    tables = json.loads(compiled)
    if not isinstance(tables, dict):
        raise ValueError("a compiled lexicon must be a JSON object")
    return tables


def analyze(form: str, tables: Mapping[str, Table]) -> List[Tuple[str, str]]:
    """Every (lemma, slot) pair whose table contains the form, in lexicon then slot order."""
    return [(lemma, slot) for lemma, table in tables.items()
            for slot, candidate in table.items() if candidate == form]


def syncretic_forms(table: Table) -> Dict[str, List[str]]:
    """Forms that fill more than one slot of a table, with the slots they fill."""
    slots_by_form: Dict[str, List[str]] = defaultdict(list)
    for slot, form in table.items():
        slots_by_form[form].append(slot)
    return {form: slots for form, slots in slots_by_form.items() if len(slots) > 1}


def irregular_slots(lemma: str, verb_class: str, table: Table) -> List[str]:
    """Slots where a table differs from the fully regular conjugation of its lemma."""
    regular = conjugate(lemma, verb_class)
    return [slot for slot in SLOTS if table.get(slot) != regular[slot]]
