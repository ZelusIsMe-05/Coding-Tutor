"""Sentence- and corpus-level evaluation reports for parallel system outputs."""

from typing import Dict, Iterable, List, Mapping, Sequence, Union

from plumbline.measures import Direction, MetricId
from plumbline.registry import lookup_scorer

MetricName = Union[str, MetricId]


def sentence_scores(hypotheses: Sequence[str], references: Sequence[str], metric: MetricName) -> List[float]:
    """Score every sentence pair on its own with one metric."""
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} references")
    scorer = lookup_scorer(metric)
    return [scorer.finish(scorer.stats(hyp, ref)) for hyp, ref in zip(hypotheses, references)]


def macro_average(hypotheses: Sequence[str], references: Sequence[str], metric: MetricName) -> float:
    """Mean of the sentence-level scores, every sentence weighing the same."""
    scores = sentence_scores(hypotheses, references, metric)
    if not scores:
        raise ValueError("cannot average over an empty corpus")
    return sum(scores) / len(scores)


def worst_sentences(hypotheses: Sequence[str], references: Sequence[str], metric: MetricName,
                    k: int = 3) -> List[int]:
    """Indices of the k sentences that score worst under the metric, worst first."""
    scores = sentence_scores(hypotheses, references, metric)
    scorer = lookup_scorer(metric)
    sign = 1 if scorer.direction is Direction.HIGHER_IS_BETTER else -1
    return sorted(range(len(scores)), key=lambda i: (sign * scores[i], i))[:k]


def corpus_report(hypotheses: Sequence[str], references: Sequence[str],
                  metrics: Iterable[MetricName]) -> Dict[MetricId, float]:
    """
    Computes a corpus-level score for each requested metric over parallel lists of system outputs and reference texts. Each requested metric may be given as a metric identifier or as a name; names are resolved the same way as everywhere else in the project, so aliases and differently cased or hyphenated spellings work, and a name that resolves to no metric raises the project's lookup error. A metric requested several times, under any spelling, is scored once. Scores are micro-averaged: the metric's sufficient statistics are computed for every sentence pair, summed over the whole corpus, and only then turned into a score, so this is not the mean of sentence-level scores. The report is keyed by metric identifier, in order of first request. Raises ValueError if the two lists differ in length or are empty.

    Input-Output Arguments
    :param hypotheses: Sequence[str]. The system outputs, one per sentence.
    :param references: Sequence[str]. The reference texts, aligned with the hypotheses.
    :param metrics: Iterable[Union[str, MetricId]]. The metrics to compute.
    :return: Dict[MetricId, float]. The corpus score of each requested metric.
    """
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} references")
    if not references:
        raise ValueError("cannot score an empty corpus")
    report = {}
    for name in metrics:
        scorer = lookup_scorer(name)
        if scorer.metric in report:
            continue
        per_sentence = [scorer.stats(hyp, ref) for hyp, ref in zip(hypotheses, references)]
        totals = [sum(column) for column in zip(*per_sentence)]
        report[scorer.metric] = scorer.finish(totals)
    return report


def improvements(baseline: Mapping[MetricId, float], candidate: Mapping[MetricId, float]) -> Dict[MetricId, bool]:
    """For every metric in both reports, whether the candidate is strictly better than the baseline."""
    result = {}
    for metric, base_score in baseline.items():
        if metric not in candidate:
            continue
        direction = lookup_scorer(metric).direction
        result[metric] = (candidate[metric] - base_score) * direction.value > 0
    return result


def format_report(report: Mapping[MetricId, float], digits: int = 4) -> str:
    """Render a report as 'name: score' lines sorted by metric name."""
    lines = [f"{metric.value}: {score:.{digits}f}" for metric, score in report.items()]
    return "\n".join(sorted(lines))
