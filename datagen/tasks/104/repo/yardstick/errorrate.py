"""Corpus-level error rates for speech recognition output."""

from dataclasses import asdict, dataclass
from typing import Dict, Sequence

from yardstick.align import align_tokens
from yardstick.textnorm import char_units, normalize_transcript


@dataclass(frozen=True)
class CorpusErrors:
    """Pooled alignment counts of a scored corpus, with the number of utterances and the error rate."""

    hits: int
    substitutions: int
    deletions: int
    insertions: int
    utterances: int
    rate: float

    @property
    def errors(self) -> int:
        """Total number of substitutions, deletions and insertions."""
        return self.substitutions + self.deletions + self.insertions

    @property
    def reference_units(self) -> int:
        """Number of reference units: hits, substitutions and deletions."""
        return self.hits + self.substitutions + self.deletions

    def as_dict(self) -> Dict[str, float]:
        """Plain dict of every field, for JSON reports."""
        return asdict(self)


def match_error_rate(hits: int, substitutions: int, deletions: int, insertions: int) -> float:
    """Bounded error rate (S + D + I) / (H + S + D + I), always between 0 and 1.

    Unlike WER, insertions cannot push it above 1. Returns 0.0 when there is nothing to score.
    """
    errors = substitutions + deletions + insertions
    total = hits + errors
    return errors / total if total else 0.0


def word_information_lost(hits: int, substitutions: int, deletions: int, insertions: int) -> float:
    """WIL = 1 - H^2 / ((H + S + D) * (H + S + I)); 0.0 when both sides are empty."""
    ref_len = hits + substitutions + deletions
    hyp_len = hits + substitutions + insertions
    if ref_len == 0 or hyp_len == 0:
        return 0.0 if ref_len == hyp_len else 1.0
    return 1.0 - hits * hits / (ref_len * hyp_len)


def corpus_error_rate(hypotheses: Sequence[str], references: Sequence[str], unit: str = "word") -> CorpusErrors:
    """
    Scores a corpus of recognizer hypotheses against their references and returns the pooled error counts. Each hypothesis is paired with the reference at the same position; both are normalized the same way as in every other scorer of the project and split either into words or, for unit "char", into the project's character scoring units. Each pair is aligned with the project's scoring alignment, and the hit, substitution, deletion and insertion counts are summed over the whole corpus. The reported rate is the project's bounded error rate computed once from the pooled counts (not an average of per-utterance rates), rounded to 4 decimal places. An empty corpus, or one where nothing is left to score after normalization, has rate 0.0. A different number of hypotheses and references, or a unit other than "word" or "char", raises a ValueError.

    Input-Output Arguments
    :param hypotheses: Sequence[str]. The recognizer outputs, one transcript per utterance.
    :param references: Sequence[str]. The reference transcripts, in the same order as the hypotheses.
    :param unit: str, optional. The scoring unit, "word" or "char". Defaults to "word".
    :return: CorpusErrors. The pooled hit, substitution, deletion and insertion counts, the number of utterances and the rate.
    """
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} references")
    if unit not in ("word", "char"):
        raise ValueError(f"unknown unit {unit!r}; expected 'word' or 'char'")
    hits = substitutions = deletions = insertions = 0
    for hypothesis, reference in zip(hypotheses, references):
        ref_text = normalize_transcript(reference)
        hyp_text = normalize_transcript(hypothesis)
        if unit == "word":
            ref_units, hyp_units = ref_text.split(), hyp_text.split()
        else:
            ref_units, hyp_units = char_units(ref_text), char_units(hyp_text)
        h, s, d, i = align_tokens(ref_units, hyp_units)
        hits += h
        substitutions += s
        deletions += d
        insertions += i
    rate = match_error_rate(hits, substitutions, deletions, insertions)
    return CorpusErrors(hits=hits, substitutions=substitutions, deletions=deletions,
                        insertions=insertions, utterances=len(references), rate=round(rate, 4))


def format_errors(errors: CorpusErrors, label: str = "") -> str:
    """One-line summary such as 'sys-a  MER 12.50%  (S=3 D=1 I=0, 4 utts)'."""
    prefix = f"{label}  " if label else ""
    return (f"{prefix}MER {errors.rate:.2%}  "
            f"(S={errors.substitutions} D={errors.deletions} I={errors.insertions}, {errors.utterances} utts)")


def relative_reduction(baseline: CorpusErrors, system: CorpusErrors) -> float:
    """Relative error-rate reduction of system over baseline, e.g. 0.25 for a quarter fewer errors."""
    if baseline.rate == 0.0:
        return 0.0
    return (baseline.rate - system.rate) / baseline.rate
