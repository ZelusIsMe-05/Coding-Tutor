"""Association weights that turn raw co-occurrence counts into word vectors."""

import math
from typing import Dict

from contour.cooc import CooccurrenceTable

# Exponent applied to context counts before normalizing (Levy et al., 2015).
CONTEXT_ALPHA = 0.75


def smoothed_context_probs(
    table: CooccurrenceTable, alpha: float = CONTEXT_ALPHA
) -> Dict[str, float]:
    """Context distribution with every count raised to ``alpha`` before normalizing.

    The exponent flattens the distribution, which gives rare contexts more mass.
    """
    powered = {context: count ** alpha for context, count in table.context_totals().items()}
    norm = sum(powered.values())
    return {context: value / norm for context, value in powered.items()}


def ppmi_vector(
    table: CooccurrenceTable, word: str, alpha: float = CONTEXT_ALPHA
) -> Dict[str, float]:
    """Positive PMI weights (log base 2) of a word's contexts.

    PMI(w, c) = log2(P(w, c) / (P(w) * P_alpha(c))), where P_alpha is the smoothed
    context distribution. Contexts whose PMI is not positive are left out, so the
    result is sparse; an unseen word gives an empty dict.
    """
    row = table.row(word)
    word_total = sum(row.values())
    if not word_total:
        return {}
    grand_total = table.total()
    context_probs = smoothed_context_probs(table, alpha)
    weights = {}
    for context, count in row.items():
        joint = count / grand_total
        pmi = math.log2(joint / ((word_total / grand_total) * context_probs[context]))
        if pmi > 0:
            weights[context] = pmi
    return weights


def ppmi_rows(table: CooccurrenceTable, alpha: float = CONTEXT_ALPHA) -> Dict[str, Dict[str, float]]:
    """PPMI vectors of every word in the table."""
    return {word: ppmi_vector(table, word, alpha) for word in table.words()}
