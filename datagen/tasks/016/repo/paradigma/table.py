"""Inflection tables: every form of one lemma, keyed by its feature bundle."""

import re
from typing import Dict, Iterable, List, Optional

from paradigma.errors import TableFormatError
from paradigma.features import normalize_features, word_class

# Cells are separated by tabs or by runs of at least two spaces (column-aligned files),
# so multiword forms such as "will walk" keep their single inner space.
_CELL_BREAK = re.compile(r"\t+| {2,}")


class Paradigm:
    """All inflected forms of a single lemma, keyed by normalized feature bundles."""

    def __init__(self, lemma: str, forms: Optional[Dict[str, str]] = None) -> None:
        # Keys must already be normalized bundles.
        self.lemma = lemma
        self._forms: Dict[str, str] = dict(forms or {})

    @staticmethod
    def _split_row(row: str) -> List[str]:
        """Split a table row into stripped cells; a tab or a run of two or more spaces separates cells."""
        return [cell.strip() for cell in _CELL_BREAK.split(row.strip())]

    @classmethod
    def from_rows(cls, rows: Iterable[str]) -> "Paradigm":
        """
        Builds a paradigm from the lines of a plain-text inflection table. Every data line holds three cells, the lemma, the inflected form and its feature bundle, separated according to the project's table layout; blank lines and lines whose first non-space character is '#' are ignored. Feature bundles are stored in the same canonical spelling that lookups use, so two lines whose bundles differ only in spelling describe the same cell. A line with the wrong number of cells, a lemma different from the first data line's, or a bundle that an earlier line already filled raises the project's table-format error carrying the 1-based number of the offending line; a table without any data line raises the same error with line number 0.

        Input-Output Arguments
        :param cls: Paradigm. The class to instantiate.
        :param rows: Iterable[str]. The lines of the table, in file order.
        :return: Paradigm. A paradigm for the table's lemma with one form per feature bundle.
        """
        lemma: Optional[str] = None
        forms: Dict[str, str] = {}
        for lineno, row in enumerate(rows, start=1):
            if not row.strip() or row.lstrip().startswith("#"):
                continue
            cells = cls._split_row(row)
            if len(cells) != 3:
                raise TableFormatError(lineno, f"expected 3 cells, found {len(cells)}")
            row_lemma, form, features = cells
            if lemma is None:
                lemma = row_lemma
            elif row_lemma != lemma:
                raise TableFormatError(lineno, f"lemma {row_lemma!r} differs from {lemma!r}")
            bundle = normalize_features(features)
            if bundle in forms:
                raise TableFormatError(lineno, f"feature bundle {bundle} is filled twice")
            forms[bundle] = form
        if lemma is None:
            raise TableFormatError(0, "the table has no data lines")
        return cls(lemma, forms)

    def form(self, features: str) -> Optional[str]:
        """The form filling a feature bundle written in any accepted spelling, or None."""
        return self._forms.get(normalize_features(features))

    def bundles(self) -> List[str]:
        """Normalized feature bundles present in the table, sorted."""
        return sorted(self._forms)

    def word_classes(self) -> List[str]:
        """Distinct word classes mentioned by the table's bundles, sorted."""
        return sorted({word_class(b) for b in self._forms} - {""})

    def to_rows(self) -> List[str]:
        """Serialize the table as tab-separated lines, one per bundle in sorted order."""
        return [f"{self.lemma}\t{self._forms[b]}\t{b}" for b in self.bundles()]

    def __len__(self) -> int:
        return len(self._forms)
