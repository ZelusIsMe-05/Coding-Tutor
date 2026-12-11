"""Comparing two systems evaluated on the same references."""

import functools
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from scorebook.errors import SegmentMismatch
from scorebook.metrics import Metric


def paired_segments(fn):
    """Check that every system output list lines up with the references before calling fn."""

    @functools.wraps(fn)
    def wrapper(metric: Metric, references: Sequence[str], *systems: Sequence[str], **kwargs):
        if not references:
            raise SegmentMismatch("there are no reference segments")
        for position, system in enumerate(systems):
            if len(system) != len(references):
                raise SegmentMismatch(
                    f"system #{position} has {len(system)} segments, expected {len(references)}"
                )
        return fn(metric, references, *systems, **kwargs)

    return wrapper


@dataclass(frozen=True)
class BootstrapOutcome:
    """Result of a paired bootstrap test of system A against system B."""

    score_a: float
    score_b: float
    wins_a: int
    samples: int

    @property
    def p_value(self) -> float:
        """Share of resamples in which A did not beat B."""
        return 1.0 - self.wins_a / self.samples


def column_sums(rows: Sequence[Sequence[float]], indices: Optional[Sequence[int]] = None) -> List[float]:
    """Add up the statistic rows picked by `indices` (every row when None), column by column."""
    picked = rows if indices is None else [rows[i] for i in indices]
    return [sum(column) for column in zip(*picked)]


@paired_segments
def corpus_score(metric: Metric, references: Sequence[str], system: Sequence[str]) -> float:
    """Corpus-level score of one system's outputs."""
    rows = [metric.segment_stats(hyp, ref) for hyp, ref in zip(system, references)]
    return metric.from_totals(column_sums(rows))


@paired_segments
def paired_bootstrap(
    metric: Metric,
    references: Sequence[str],
    system_a: Sequence[str],
    system_b: Sequence[str],
    *,
    samples: int = 1000,
    seed: int = 0,
) -> BootstrapOutcome:
    """
    Runs a paired bootstrap resampling test of whether system A beats system B on a metric. Both systems are first scored on the full evaluation set at corpus level, aggregating segments the way the metric defines. Then, `samples` times, a resample of the same size as the evaluation set is drawn with replacement from the segment positions by a random generator seeded with `seed`, and both systems are scored at corpus level on that same resample. A resample is a win for A only if A's score is strictly better than B's, taking into account whether the metric rewards higher or lower values; ties are not wins. The returned outcome records both full-set scores, A's number of wins and the number of resamples, so that its p-value is the share of resamples A did not win. Raises ValueError if `samples` is smaller than 1; mismatched segment counts are rejected before the test starts.

    Input-Output Arguments
    :param metric: Metric. The corpus metric used to compare the systems.
    :param references: Sequence[str]. The reference segments.
    :param system_a: Sequence[str]. System A's output, one segment per reference.
    :param system_b: Sequence[str]. System B's output, one segment per reference.
    :param samples: int, optional. Number of bootstrap resamples. Defaults to 1000.
    :param seed: int, optional. Seed of the random generator, so that results are reproducible. Defaults to 0.
    :return: BootstrapOutcome. The full-set scores of A and B, A's wins and the number of resamples.
    """
    if samples < 1:
        raise ValueError("samples must be at least 1")
    rows_a = [metric.segment_stats(hyp, ref) for hyp, ref in zip(system_a, references)]
    rows_b = [metric.segment_stats(hyp, ref) for hyp, ref in zip(system_b, references)]
    score_a = metric.from_totals(column_sums(rows_a))
    score_b = metric.from_totals(column_sums(rows_b))
    rng = random.Random(seed)
    n = len(references)
    wins = 0
    for _ in range(samples):
        picks = [rng.randrange(n) for _ in range(n)]
        a = metric.from_totals(column_sums(rows_a, picks))
        b = metric.from_totals(column_sums(rows_b, picks))
        if (a > b) if metric.higher_is_better else (a < b):
            wins += 1
    return BootstrapOutcome(score_a, score_b, wins, samples)


@paired_segments
def segment_deltas(
    metric: Metric, references: Sequence[str], system_a: Sequence[str], system_b: Sequence[str]
) -> List[Tuple[int, float]]:
    """Per-segment score differences (A minus B) as (index, delta), largest absolute change first."""
    deltas = []
    for index, (ref, hyp_a, hyp_b) in enumerate(zip(references, system_a, system_b)):
        delta = metric.from_totals(metric.segment_stats(hyp_a, ref)) - metric.from_totals(
            metric.segment_stats(hyp_b, ref)
        )
        deltas.append((index, delta))
    deltas.sort(key=lambda item: (-abs(item[1]), item[0]))
    return deltas


def describe(outcome: BootstrapOutcome, metric: Metric, alpha: float = 0.05) -> str:
    """One-line human-readable summary of a bootstrap outcome."""
    verdict = "significant" if outcome.p_value < alpha else "not significant"
    return (
        f"{metric.name}: A={outcome.score_a:.4f} B={outcome.score_b:.4f} "
        f"p={outcome.p_value:.3f} ({verdict} at {alpha})"
    )
