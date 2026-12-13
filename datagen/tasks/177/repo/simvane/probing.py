"""Interactive probing of a sparse word space: nearest neighbours for streams of probe words."""

from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from simvane.checks import describe, probe_error
from simvane.measures import cosine

Rows = Mapping[str, Mapping[str, float]]
Neighbour = Tuple[str, float]
ProbeResult = Tuple[str, Optional[str], List[Neighbour]]


def parse_rows(lines: Iterable[str]) -> Dict[str, Dict[str, float]]:
    """Read rows written as 'word ctx:weight ctx:weight ...'; a word alone has an empty row."""
    rows: Dict[str, Dict[str, float]] = {}
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        word, cells = fields[0], fields[1:]
        row: Dict[str, float] = {}
        for cell in cells:
            context, sep, weight = cell.rpartition(":")
            if not sep or not context:
                raise ValueError(f"bad cell {cell!r} in the row of {word!r}")
            row[context] = float(weight)
        rows[word] = row
    return rows


def top_contexts(row: Mapping[str, float], n: int = 5) -> List[str]:
    """The n contexts with the highest weight in a row, ties broken alphabetically."""
    return [context for context, _ in sorted(row.items(), key=lambda item: (-item[1], item[0]))[:n]]


def stream_neighbours(rows: Rows, probes: Iterable[str], k: int = 3) -> Iterator[ProbeResult]:
    """
    Lazily answers a stream of probe words with their nearest neighbours in the word space. Probes are read one at a time and each one produces exactly one result before the next probe is read, so the probe stream may be endless. A probe that fails the project's probe validation (blank, a phrase, not in the vocabulary, or already answered earlier in this stream) is not an error: its result carries the validation error code and no neighbours. A valid probe gets no error code and up to k other vocabulary words, ranked by the project's similarity measure from highest to lowest with ties broken alphabetically; words whose similarity is not above zero are never listed. A k below 1 raises ValueError as soon as the stream is advanced.

    Input-Output Arguments
    :param rows: Mapping[str, Mapping[str, float]]. The word space: each vocabulary word mapped to its sparse vector of context weights.
    :param probes: Iterable[str]. The probe words, in the order they were asked.
    :param k: int, optional. The maximum number of neighbours per probe. Defaults to 3.
    :return: Iterator[Tuple[str, Optional[str], List[Tuple[str, float]]]]. One (probe, error code or None, [(neighbour, similarity), ...]) triple per probe, in input order.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    answered = set()
    for probe in probes:
        code = probe_error(probe, rows, answered)
        if code is not None:
            yield probe, code, []
            continue
        answered.add(probe)
        vector = rows[probe]
        scored = []
        for word, other in rows.items():
            if word == probe:
                continue
            similarity = cosine(vector, other)
            if similarity > 0.0:
                scored.append((-similarity, word))
        scored.sort()
        yield probe, None, [(word, -negated) for negated, word in scored[:k]]


def answered_only(results: Iterable[ProbeResult]) -> Iterator[Tuple[str, List[Neighbour]]]:
    """Drop the rejected probes from a result stream, keeping (probe, neighbours) pairs."""
    for probe, code, neighbours in results:
        if code is None:
            yield probe, neighbours


def report_lines(results: Iterable[ProbeResult], digits: int = 3) -> Iterator[str]:
    """Render a result stream as report lines, one per probe."""
    for probe, code, neighbours in results:
        if code is not None:
            yield f"{probe!r}\t{describe(code)}"
        elif not neighbours:
            yield f"{probe}\t(no neighbours)"
        else:
            cells = ", ".join(f"{word} {score:.{digits}f}" for word, score in neighbours)
            yield f"{probe}\t{cells}"


def neighbour_overlap(first: List[Neighbour], second: List[Neighbour]) -> float:
    """Share of neighbour words two answers have in common (Jaccard over the word sets)."""
    a = {word for word, _ in first}
    b = {word for word, _ in second}
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
