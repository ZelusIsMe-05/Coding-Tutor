"""Corpus-level evaluation metrics and the registry that resolves their names."""

import math
from collections import Counter
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

CorpusMetric = Callable[[Sequence[str], Sequence[str]], float]


class UnknownMetric(KeyError):
    """Raised when a metric name or alias is not in the registry."""


def edit_distance(source: Sequence, target: Sequence) -> int:
    """Levenshtein distance between two token or character sequences, all edits costing 1."""
    prev = list(range(len(target) + 1))
    for i, a in enumerate(source, 1):
        cur = [i]
        for j, b in enumerate(target, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1]


def _check_lengths(hypotheses: Sequence[str], references: Sequence[str]) -> None:
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses for {len(references)} references")


def corpus_wer(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Word error rate of a corpus: all word edits over all reference words, as a fraction (0.0 if empty)."""
    _check_lengths(hypotheses, references)
    edits = sum(edit_distance(h.split(), r.split()) for h, r in zip(hypotheses, references))
    words = sum(len(r.split()) for r in references)
    return edits / words if words else 0.0


def corpus_cer(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Character error rate of a corpus on whitespace-normalized text, single spaces counted."""
    _check_lengths(hypotheses, references)
    hyps = [" ".join(h.split()) for h in hypotheses]
    refs = [" ".join(r.split()) for r in references]
    chars = sum(len(r) for r in refs)
    return sum(edit_distance(h, r) for h, r in zip(hyps, refs)) / chars if chars else 0.0


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(hypotheses: Sequence[str], references: Sequence[str], max_n: int = 4) -> float:
    """Corpus BLEU on a 0-100 scale: clipped n-gram matches pooled over all segments,
    add-one smoothing for n > 1, and a brevity penalty on the total lengths."""
    _check_lengths(hypotheses, references)
    matches, totals = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for hypothesis, reference in zip(hypotheses, references):
        hyp_tokens, ref_tokens = hypothesis.split(), reference.split()
        hyp_len += len(hyp_tokens)
        ref_len += len(ref_tokens)
        for n in range(1, max_n + 1):
            ref_counts = _ngrams(ref_tokens, n)
            matches[n - 1] += sum(min(c, ref_counts[g]) for g, c in _ngrams(hyp_tokens, n).items())
            totals[n - 1] += max(len(hyp_tokens) - n + 1, 0)
    if hyp_len == 0 or matches[0] == 0:
        return 0.0
    log_precision = math.log(matches[0] / totals[0])
    for n in range(1, max_n):
        log_precision += math.log((matches[n] + 1) / (totals[n] + 1))
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return 100.0 * brevity * math.exp(log_precision / max_n)


def exact_match(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Percentage (0-100) of segments whose hypothesis equals the reference up to whitespace."""
    _check_lengths(hypotheses, references)
    if not references:
        return 0.0
    hits = sum(h.split() == r.split() for h, r in zip(hypotheses, references))
    return 100.0 * hits / len(references)


_REGISTRY: Dict[str, CorpusMetric] = {
    "wer": corpus_wer,
    "cer": corpus_cer,
    "bleu": corpus_bleu,
    "exact": exact_match,
}
_ALIASES: Dict[str, str] = {
    "word-error-rate": "wer",
    "char-error-rate": "cer",
    "character-error-rate": "cer",
    "bleu-4": "bleu",
    "em": "exact",
    "exact-match": "exact",
}


def canonical_name(name: str) -> str:
    """Normalize a metric name: trimmed, lower-cased, '_' and spaces read as '-', aliases resolved."""
    key = "-".join(name.strip().lower().replace("_", " ").split())
    return _ALIASES.get(key, key)


def lookup_metric(name: str) -> CorpusMetric:
    """Resolve a metric name or alias to its corpus-level function, called as fn(hypotheses, references).

    Raises UnknownMetric when the name is not registered.
    """
    key = canonical_name(name)
    if key not in _REGISTRY:
        raise UnknownMetric(name)
    return _REGISTRY[key]


def register_metric(name: str, fn: CorpusMetric, aliases: Iterable[str] = ()) -> None:
    """Add a metric and its aliases to the registry, replacing a metric of the same name."""
    key = "-".join(name.strip().lower().replace("_", " ").split())
    _REGISTRY[key] = fn
    for alias in aliases:
        _ALIASES["-".join(alias.strip().lower().replace("_", " ").split())] = key


def available_metrics() -> List[Tuple[str, List[str]]]:
    """Every registered metric name with its sorted aliases, sorted by name."""
    return [(name, sorted(a for a, target in _ALIASES.items() if target == name))
            for name in sorted(_REGISTRY)]
