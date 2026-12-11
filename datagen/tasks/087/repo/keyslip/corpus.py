"""Reading typo corpora stored as tab-separated (intended, typed) pairs."""

from typing import Iterable, List, Tuple

from keyslip.errors import PairFormatError


def read_pairs(lines: Iterable[str]) -> List[Tuple[str, str]]:
    """Parse 'intended<TAB>typed' lines; blank lines and '#' comments are skipped."""
    pairs = []
    for line_no, raw in enumerate(lines, start=1):
        line = raw.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 2 or not all(parts):
            raise PairFormatError(line_no, line)
        pairs.append((parts[0], parts[1]))
    return pairs
