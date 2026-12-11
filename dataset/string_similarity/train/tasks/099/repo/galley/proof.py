"""Character-level comparison of OCR lines with their proofread reference."""

from itertools import groupby, zip_longest
from typing import List, Sequence, Tuple


def to_cigar(ops: Sequence[str]) -> str:
    """Run-length encode alignment ops as CIGAR text: every run is written as its length
    followed by the op, even a run of one, e.g. ['=', '=', 'X', 'I'] -> '2=1X1I'."""
    return "".join(f"{len(list(run))}{op}" for op, run in groupby(ops))


class LineAligner:
    """Aligns recognized lines with reference lines character by character."""

    def __init__(self, ignore_case: bool = False) -> None:
        self.ignore_case = ignore_case

    def _ops(self, recognized: str, reference: str) -> List[str]:
        """Cheapest alignment of a recognized line to its reference, one op per column:
        '=' same character, 'X' different character, 'I' extra character in the recognized
        line, 'D' reference character missing from it. Ties prefer 'X', then 'I', then 'D'."""
        got, want = recognized, reference
        if self.ignore_case:
            got, want = got.casefold(), want.casefold()
        rows, cols = len(got), len(want)
        cost = [[i + j if i == 0 or j == 0 else 0 for j in range(cols + 1)] for i in range(rows + 1)]
        for i in range(1, rows + 1):
            for j in range(1, cols + 1):
                cost[i][j] = min(cost[i - 1][j - 1] + (got[i - 1] != want[j - 1]),
                                 cost[i - 1][j] + 1, cost[i][j - 1] + 1)
        ops: List[str] = []
        i, j = rows, cols
        while i or j:
            if i and j and cost[i][j] == cost[i - 1][j - 1] + (got[i - 1] != want[j - 1]):
                ops.append("=" if got[i - 1] == want[j - 1] else "X")
                i, j = i - 1, j - 1
            elif i and cost[i][j] == cost[i - 1][j] + 1:
                ops.append("I")
                i -= 1
            else:
                ops.append("D")
                j -= 1
        ops.reverse()
        return ops

    def line_report(
        self, recognized: Sequence[str], reference: Sequence[str], first_line: int = 1
    ) -> List[Tuple[int, str]]:
        """
        Compares a page of recognized lines with its proofread reference, line by line, and reports every line that does not match. Lines are paired by position; when one side has more lines, each extra line is compared with an empty line. Whitespace at the end of a line is ignored. A reported line is given as its line number (the first pair is numbered first_line) together with the character alignment of the recognized line against the reference line, written in the project's compact CIGAR notation. Lines whose alignment consists only of matches are left out; with an aligner that ignores case, lines that differ only in letter case therefore count as matching. Raises ValueError if first_line is negative.

        Input-Output Arguments
        :param self: LineAligner. The aligner, which decides how characters are compared and aligned.
        :param recognized: Sequence[str]. The lines produced by the OCR engine, in page order.
        :param reference: Sequence[str]. The proofread lines of the same page, in page order.
        :param first_line: int, optional. Number given to the first pair of lines. Defaults to 1.
        :return: List[Tuple[int, str]]. (line number, CIGAR string) pairs for the differing lines, in page order.
        """
        if first_line < 0:
            raise ValueError("first_line must not be negative")
        report: List[Tuple[int, str]] = []
        pairs = zip_longest(recognized, reference, fillvalue="")
        for number, (got, want) in enumerate(pairs, start=first_line):
            ops = self._ops(got.rstrip(), want.rstrip())
            if all(op == "=" for op in ops):
                continue
            report.append((number, to_cigar(ops)))
        return report

    def character_error_rate(self, recognized: Sequence[str], reference: Sequence[str]) -> float:
        """Edits over all paired lines divided by the number of reference characters."""
        total = sum(len(line.rstrip()) for line in reference)
        if total == 0:
            raise ValueError("the reference page is empty")
        edits = 0
        for got, want in zip_longest(recognized, reference, fillvalue=""):
            edits += sum(op != "=" for op in self._ops(got.rstrip(), want.rstrip()))
        return edits / total
