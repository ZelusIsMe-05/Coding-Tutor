"""A lexicon of surface forms with weighted morphological readings.

Each surface form maps to its readings, keyed by (lemma, slot), with a weight that
says how likely that reading is. Every write goes through a transaction so that a
batch that fails half-way never leaves part of its entries behind.
"""

from collections import Counter
from contextlib import contextmanager
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from flexure.weights import slot_weight

Reading = Tuple[str, str, float]
Store = Dict[str, Dict[Tuple[str, str], float]]


class FormLexicon:
    """Surface forms mapped to weighted (lemma, slot) readings."""

    def __init__(self) -> None:
        self._entries: Store = {}

    @contextmanager
    def _transaction(self) -> Iterator[Store]:
        """Yield a working copy of the entries; it replaces them only if the block ends without error."""
        draft = {form: dict(readings) for form, readings in self._entries.items()}
        yield draft
        self._entries = {form: readings for form, readings in draft.items() if readings}

    def __len__(self) -> int:
        """Number of distinct surface forms."""
        return len(self._entries)

    def __contains__(self, form: str) -> bool:
        return form in self._entries

    def add_form(self, form: str, lemma: str, slot: str, weight: Optional[float] = None) -> None:
        """Record one reading of a form; the weight defaults to the slot's own weight."""
        if weight is None:
            weight = slot_weight(slot)
        with self._transaction() as draft:
            draft.setdefault(form, {})[(lemma, slot)] = weight

    def analyses(self, form: str) -> List[Reading]:
        """(lemma, slot, weight) readings of a form, heaviest first, then by lemma and slot."""
        found = self._entries.get(form, {})
        readings = [(lemma, slot, weight) for (lemma, slot), weight in found.items()]
        return sorted(readings, key=lambda r: (-r[2], r[0], r[1]))

    def best_analysis(self, form: str) -> Optional[Reading]:
        """The heaviest reading of a form, or None for an unknown form."""
        readings = self.analyses(form)
        return readings[0] if readings else None

    def weight_of(self, form: str, lemma: str, slot: str) -> float:
        """Weight of one reading, 0.0 when the lexicon does not have it."""
        return self._entries.get(form, {}).get((lemma, slot), 0.0)

    def lemmas(self) -> List[str]:
        """Sorted lemmas that have at least one reading."""
        return sorted({lemma for readings in self._entries.values() for lemma, _ in readings})

    def ambiguous_forms(self) -> List[str]:
        """Sorted forms whose readings belong to more than one lemma."""
        return sorted(
            form for form, readings in self._entries.items()
            if len({lemma for lemma, _ in readings}) > 1
        )

    def add_paradigm(self, lemma: str, table: Mapping[str, str]) -> int:
        """
        Adds a whole inflection table of a lemma to the lexicon and returns how many readings were stored. Each filled cell becomes a reading (lemma, slot) of its surface form, weighted with the project's paradigm-cell weighting, which depends on the cell's grammatical features and on syncretism: cells of this table that have the same surface form share the weight among themselves. Cells whose form is the empty string or a single dash are gaps of a defective paradigm and are skipped. A reading that the lexicon already holds gets the new weight, and readings of other lemmas are kept. The table is all-or-nothing: if any cell cannot be weighted, the error propagates and the lexicon is left exactly as it was before the call. A blank lemma raises ValueError.

        Input-Output Arguments
        :param self: FormLexicon. The lexicon that receives the readings.
        :param lemma: str. Dictionary form of the word whose paradigm is added.
        :param table: Mapping[str, str]. Slot name (for example 'N.PL.GEN') to the surface form that fills the cell.
        :return: int. Number of readings stored, gaps excluded.
        """
        if not lemma.strip():
            raise ValueError("lemma must not be blank")
        cells = [(slot, form) for slot, form in table.items() if form not in ("", "-")]
        shared = Counter(form for _, form in cells)
        with self._transaction() as draft:
            for slot, form in cells:
                weight = slot_weight(slot, shared[form])
                draft.setdefault(form, {})[(lemma, slot)] = weight
        return len(cells)

    def paradigm_of(self, lemma: str) -> Dict[str, str]:
        """Rebuild the {slot: form} table of a lemma, sorted by slot."""
        table: Dict[str, str] = {}
        for form, readings in self._entries.items():
            for owner, slot in readings:
                if owner == lemma:
                    table[slot] = form
        return dict(sorted(table.items()))

    def drop_lemma(self, lemma: str) -> int:
        """Remove every reading of a lemma and return how many were removed."""
        removed = 0
        with self._transaction() as draft:
            for readings in draft.values():
                for key in [key for key in readings if key[0] == lemma]:
                    del readings[key]
                    removed += 1
        return removed

    def merge(self, other: "FormLexicon") -> None:
        """Add another lexicon's readings, summing the weights of readings both have."""
        with self._transaction() as draft:
            for form, readings in other._entries.items():
                target = draft.setdefault(form, {})
                for key, weight in readings.items():
                    target[key] = round(target.get(key, 0.0) + weight, 4)

    def prune(self, min_weight: float) -> int:
        """Drop the readings lighter than `min_weight` and return how many were dropped."""
        dropped = 0
        with self._transaction() as draft:
            for readings in draft.values():
                for key in [key for key, weight in readings.items() if weight < min_weight]:
                    del readings[key]
                    dropped += 1
        return dropped

    def forms_of(self, lemma: str) -> List[str]:
        """Sorted distinct surface forms that have a reading of the lemma."""
        return sorted(
            form for form, readings in self._entries.items()
            if any(owner == lemma for owner, _ in readings)
        )

    def lemma_mass(self, lemma: str) -> float:
        """Total weight of a lemma's readings, rounded to 4 decimals."""
        return round(sum(
            weight
            for readings in self._entries.values()
            for (owner, _), weight in readings.items()
            if owner == lemma
        ), 4)

    def to_records(self) -> List[Tuple[str, str, str, float]]:
        """Flatten the lexicon to sorted (form, lemma, slot, weight) records."""
        return sorted(
            (form, lemma, slot, weight)
            for form, readings in self._entries.items()
            for (lemma, slot), weight in readings.items()
        )

    @classmethod
    def from_records(cls, records: Iterable[Tuple[str, str, str, float]]) -> "FormLexicon":
        """Build a lexicon from (form, lemma, slot, weight) records."""
        lexicon = cls()
        with lexicon._transaction() as draft:
            for form, lemma, slot, weight in records:
                draft.setdefault(form, {})[(lemma, slot)] = float(weight)
        return lexicon
