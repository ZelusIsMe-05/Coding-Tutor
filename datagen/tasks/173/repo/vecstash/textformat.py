"""Reading word vectors from the plain-text 'word v1 v2 ...' format."""

from typing import Iterable, Iterator, List, Tuple


def parse_vector_line(line: str) -> Tuple[str, List[float]]:
    """Split one 'word v1 v2 ...' line into the word and its float components."""
    parts = line.split()
    if len(parts) < 2:
        raise ValueError(f"malformed vector line: {line!r}")
    return parts[0], [float(x) for x in parts[1:]]


def iter_vectors(lines: Iterable[str]) -> Iterator[Tuple[str, List[float]]]:
    """Yield (word, vector) pairs, skipping blank lines and an optional 'count dims' header line."""
    for number, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        fields = stripped.split()
        if number == 0 and len(fields) == 2 and all(f.isdigit() for f in fields):
            continue
        yield parse_vector_line(stripped)
