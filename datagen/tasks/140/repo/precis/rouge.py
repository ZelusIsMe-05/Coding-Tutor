"""ROUGE scores for comparing candidate summaries with reference summaries."""

import re
from collections import Counter
from typing import Iterable, List, Tuple

Score = Tuple[float, float, float]

# Sentence and paragraph tags left in summarization data, e.g. <t> ... </t> or <s>.
_MARKUP = re.compile(r"</?[a-z]+>")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_PLURAL = re.compile(r"(sses|ies|ss|s)$")
_PLURAL_REPLACEMENT = {"sses": "ss", "ies": "y", "ss": "ss", "s": ""}


def _light_stem(token: str) -> str:
    """Strip plural endings Porter step-1a style ('ies' becomes 'y'); tokens of 3 chars or fewer stay."""
    if len(token) <= 3:
        return token
    return _PLURAL.sub(lambda match: _PLURAL_REPLACEMENT[match.group(1)], token)


class RougeScorer:
    """Scores summaries with ROUGE-N and ROUGE-L using one shared tokenization."""

    def __init__(self, stem: bool = True) -> None:
        self._stem = stem

    def _tokens(self, text: str) -> List[str]:
        """Lower-case the text, drop markup tags such as <t> or </s>, split on every
        non-alphanumeric character and, when stemming is on, strip plural endings."""
        cleaned = _MARKUP.sub(" ", text.lower())
        tokens = [token for token in _NON_ALNUM.split(cleaned) if token]
        if self._stem:
            tokens = [_light_stem(token) for token in tokens]
        return tokens

    def rouge_n(self, reference: str, candidate: str, n: int = 2) -> Score:
        """
        Computes ROUGE-N between a reference summary and a candidate summary. Both texts are tokenized the same way as everything else the scorer compares. The overlap counts each shared n-gram at most as often as it occurs in either text (clipped counts). Precision is the overlap relative to the candidate's n-grams and recall the overlap relative to the reference's n-grams; each is 0.0 when its text has no n-grams, and the F1 score (harmonic mean) is 0.0 when both are 0.0. Raises ValueError when n is smaller than 1.

        Input-Output Arguments
        :param self: RougeScorer. The scorer, which defines how texts are tokenized.
        :param reference: str. The reference (human) summary.
        :param candidate: str. The system summary to evaluate.
        :param n: int, optional. The n-gram order. Defaults to 2.
        :return: Tuple[float, float, float]. Precision, recall and F1, in that order.
        """
        if n < 1:
            raise ValueError("n must be at least 1")
        ref_tokens = self._tokens(reference)
        cand_tokens = self._tokens(candidate)
        ref_grams = Counter(zip(*(ref_tokens[i:] for i in range(n))))
        cand_grams = Counter(zip(*(cand_tokens[i:] for i in range(n))))
        overlap = sum((ref_grams & cand_grams).values())
        precision = overlap / sum(cand_grams.values()) if cand_grams else 0.0
        recall = overlap / sum(ref_grams.values()) if ref_grams else 0.0
        if precision + recall == 0:
            return (0.0, 0.0, 0.0)
        return (precision, recall, 2 * precision * recall / (precision + recall))

    def rouge_l(self, reference: str, candidate: str) -> Score:
        """ROUGE-L precision, recall and F1 from the longest common token subsequence."""
        ref, cand = self._tokens(reference), self._tokens(candidate)
        if not ref or not cand:
            return (0.0, 0.0, 0.0)
        previous = [0] * (len(cand) + 1)
        for ref_token in ref:
            current = [0]
            for j, cand_token in enumerate(cand, start=1):
                if ref_token == cand_token:
                    current.append(previous[j - 1] + 1)
                else:
                    current.append(max(previous[j], current[j - 1]))
            previous = current
        lcs = previous[-1]
        if lcs == 0:
            return (0.0, 0.0, 0.0)
        precision, recall = lcs / len(cand), lcs / len(ref)
        return (precision, recall, 2 * precision * recall / (precision + recall))

    def corpus_scores(self, pairs: Iterable[Tuple[str, str]], n: int = 2) -> Score:
        """Macro-average ROUGE-N over (reference, candidate) pairs; empty input raises ValueError."""
        totals = [0.0, 0.0, 0.0]
        count = 0
        for reference, candidate in pairs:
            for i, value in enumerate(self.rouge_n(reference, candidate, n)):
                totals[i] += value
            count += 1
        if count == 0:
            raise ValueError("no summary pairs to score")
        return (totals[0] / count, totals[1] / count, totals[2] / count)
