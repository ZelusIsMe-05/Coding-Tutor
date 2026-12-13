"""System runs: the outputs of one system paired with references, and their score breakdowns."""

from bisect import bisect_left
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from assize.metrics import lookup_metric

DEFAULT_EDGES: Tuple[int, ...] = (10, 20, 40)

Segment = Tuple[str, str]


def check_edges(edges: Sequence[int]) -> Tuple[int, ...]:
    """Validate length-bucket edges: positive integers in strictly increasing order."""
    result = tuple(edges)
    if not result:
        raise ValueError("at least one bucket edge is required")
    if result[0] < 1:
        raise ValueError("bucket edges must be positive")
    for low, high in zip(result, result[1:]):
        if high <= low:
            raise ValueError(f"bucket edges must increase strictly: {result}")
    return result


def parse_tsv(text: str) -> List[Segment]:
    """Read 'hypothesis<TAB>reference' lines; blank lines and '#' comments are skipped."""
    segments: List[Segment] = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"line {number}: expected 2 tab-separated fields, got {len(fields)}")
        segments.append((fields[0], fields[1]))
    return segments


def format_score(score: Optional[float], digits: int = 2) -> str:
    """Render a score for a report table; a missing score becomes '-'."""
    return "-" if score is None else f"{score:.{digits}f}"


class SystemRun:
    """The outputs of one system on a test set, paired with their references.

    Segments are kept in insertion order as (hypothesis, reference) pairs.
    Length buckets are given by `edges`, increasing inclusive upper bounds on the
    reference length in whitespace tokens: with edges (10, 20) the buckets hold
    references of 1-10, 11-20, and 21 or more tokens.
    """

    def __init__(self, name: str, edges: Sequence[int] = DEFAULT_EDGES) -> None:
        self.name = name
        self._edges = check_edges(edges)
        self._segments: List[Segment] = []

    @classmethod
    def from_tsv(cls, name: str, text: str, edges: Sequence[int] = DEFAULT_EDGES) -> "SystemRun":
        """Build a run from 'hypothesis<TAB>reference' lines."""
        run = cls(name, edges)
        run.extend(parse_tsv(text))
        return run

    def add(self, hypothesis: str, reference: str) -> None:
        """Append one segment; the reference must contain at least one token."""
        if not reference.split():
            raise ValueError("a reference needs at least one token")
        self._segments.append((hypothesis.strip(), reference.strip()))

    def extend(self, pairs: Iterable[Segment]) -> None:
        """Append several (hypothesis, reference) segments in order."""
        for hypothesis, reference in pairs:
            self.add(hypothesis, reference)

    def __len__(self) -> int:
        return len(self._segments)

    def __iter__(self) -> Iterator[Segment]:
        return iter(self._segments)

    def overall(self, metric: str) -> float:
        """Corpus-level score of the whole run under a registered metric."""
        scorer = lookup_metric(metric)
        return scorer([h for h, _ in self._segments], [r for _, r in self._segments])

    def scores_by_length(self, metric: str, min_segments: int = 1) -> List[Optional[float]]:
        """
        Breaks a corpus-level score down by reference length. Every segment of the run goes to one of the run's length buckets according to the number of whitespace-separated tokens in its reference, and each bucket is then scored as a small corpus of its own with the named metric, so the segments of a bucket are pooled, not averaged. The metric name is resolved through the project's metric registry, so the usual case-insensitive spellings and aliases are accepted and an unregistered name raises the registry's error. A bucket holding fewer than `min_segments` segments, including an empty one, gets None instead of a score. A `min_segments` below 1 raises a ValueError.

        Input-Output Arguments
        :param self: SystemRun. The run, which holds its segments and its length-bucket edges.
        :param metric: str. The name or alias of a registered corpus-level metric, such as a word error rate.
        :param min_segments: int, optional. The smallest number of segments a bucket needs to be scored. Defaults to 1.
        :return: List[Optional[float]]. One entry per length bucket, shortest references first and the open-ended bucket last.
        """
        if min_segments < 1:
            raise ValueError("min_segments must be at least 1")
        scorer = lookup_metric(metric)
        hypotheses: List[List[str]] = [[] for _ in range(len(self._edges) + 1)]
        references: List[List[str]] = [[] for _ in range(len(self._edges) + 1)]
        for hypothesis, reference in self._segments:
            bucket = bisect_left(self._edges, len(reference.split()))
            hypotheses[bucket].append(hypothesis)
            references[bucket].append(reference)
        return [scorer(hyps, refs) if len(refs) >= min_segments else None
                for hyps, refs in zip(hypotheses, references)]

    def bucket_labels(self) -> List[str]:
        """Readable label of every length bucket, such as '1-10', '11-20' and '21+'."""
        labels = []
        low = 1
        for edge in self._edges:
            labels.append(f"{low}-{edge}")
            low = edge + 1
        labels.append(f"{low}+")
        return labels

    def bucket_sizes(self) -> List[int]:
        """Number of segments in every length bucket."""
        sizes = [0] * (len(self._edges) + 1)
        for _, reference in self._segments:
            sizes[bisect_left(self._edges, len(reference.split()))] += 1
        return sizes

    def length_report(self, metric: str, min_segments: int = 1) -> List[Dict[str, object]]:
        """One row per length bucket with its label, its size and its score."""
        scores = self.scores_by_length(metric, min_segments)
        return [{"bucket": label, "segments": size, "score": score}
                for label, size, score in zip(self.bucket_labels(), self.bucket_sizes(), scores)]

    def subset(self, keep: Callable[[str, str], bool], name: Optional[str] = None) -> "SystemRun":
        """A new run with the same edges that holds only the segments `keep` accepts."""
        run = SystemRun(name or self.name, self._edges)
        run.extend(segment for segment in self._segments if keep(*segment))
        return run


def compare_runs(baseline: SystemRun, candidate: SystemRun, metric: str,
                 min_segments: int = 1) -> List[Optional[float]]:
    """Per-bucket score of `candidate` minus that of `baseline`; None where either is missing."""
    if baseline.bucket_labels() != candidate.bucket_labels():
        raise ValueError("runs use different length buckets")
    deltas: List[Optional[float]] = []
    for base, cand in zip(baseline.scores_by_length(metric, min_segments),
                          candidate.scores_by_length(metric, min_segments)):
        deltas.append(None if base is None or cand is None else cand - base)
    return deltas


def render_report(run: SystemRun, metric: str, min_segments: int = 1, digits: int = 2) -> str:
    """Plain-text table of a run's length report, one bucket per line."""
    rows = run.length_report(metric, min_segments)
    width = max(len(str(row["bucket"])) for row in rows)
    lines = [f"{run.name}: {metric} by reference length"]
    for row in rows:
        lines.append(f"  {str(row['bucket']).ljust(width)}  n={row['segments']:<4} "
                     f"{format_score(row['score'], digits)}")  # type: ignore[arg-type]
    return "\n".join(lines)
