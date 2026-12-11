"""Human-readable views of string alignments."""

from dataclasses import dataclass
from typing import Iterable, List, Tuple

from akin.align import align


@dataclass(frozen=True)
class AlignmentRows:
    """Three equally long rows that show an alignment, plus its number of edits."""

    top: str
    gutter: str
    bottom: str
    edits: int = 0

    def __str__(self) -> str:
        return "\n".join((self.top, self.gutter, self.bottom))

    @property
    def identity(self) -> float:
        """Share of columns that are matches; 1.0 for an empty alignment."""
        return self.gutter.count("|") / len(self.gutter) if self.gutter else 1.0


def render_alignment(source: str, target: str) -> AlignmentRows:
    """
    Lays out the optimal alignment of two strings, as the aligner of the project computes it, in three rows of equal length: the source row, a marker row and the target row. Every alignment column puts one character in each row; a character that is missing on one side (an insertion or a deletion) is shown as '-' in that row. The marker row has '|' under the columns the aligner treats as matching, '.' under substitutions and a space under insertions and deletions. The number of edits is the number of columns that are not matches. Two empty strings give three empty rows and no edits.

    Input-Output Arguments
    :param source: str. The string shown in the top row.
    :param target: str. The string shown in the bottom row.
    :return: AlignmentRows. The source, marker and target rows and the number of edits.
    """
    top: List[str] = []
    gutter: List[str] = []
    bottom: List[str] = []
    edits = 0
    for op, source_char, target_char in align(source, target):
        top.append(source_char or "-")
        bottom.append(target_char or "-")
        if op == "M":
            gutter.append("|")
        else:
            gutter.append("." if op == "S" else " ")
            edits += 1
    return AlignmentRows(top="".join(top), gutter="".join(gutter), bottom="".join(bottom), edits=edits)


def render_many(pairs: Iterable[Tuple[str, str]]) -> str:
    """Render several alignments, separated by blank lines."""
    return "\n\n".join(str(render_alignment(source, target)) for source, target in pairs)
