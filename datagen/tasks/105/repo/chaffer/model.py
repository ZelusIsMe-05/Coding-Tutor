"""Two-class multinomial Naive Bayes whose weights are kept in bits."""

import math
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Tuple


class BinaryNB:
    """Naive Bayes filter for one positive class (e.g. spam) against the rest.

    Every weight is a base-2 log ratio, so scores are log-odds measured in bits.
    """

    def __init__(self, prior_bits: float, token_bits: Mapping[str, float]) -> None:
        self.prior_bits = float(prior_bits)
        self.token_bits: Dict[str, float] = dict(token_bits)

    @classmethod
    def fit(cls, examples: Iterable[Tuple[Mapping[str, int], bool]], alpha: float = 1.0) -> "BinaryNB":
        """Train from (feature counts, is_positive) pairs with add-alpha smoothing."""
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        docs = {True: 0, False: 0}
        counts = {True: Counter(), False: Counter()}
        for features, positive in examples:
            docs[bool(positive)] += 1
            counts[bool(positive)].update(features)
        if not docs[True] or not docs[False]:
            raise ValueError("training data must contain both classes")
        vocab = set(counts[True]) | set(counts[False])
        totals = {label: sum(counts[label].values()) + alpha * len(vocab) for label in (True, False)}
        token_bits = {
            tok: math.log2((counts[True][tok] + alpha) / totals[True])
            - math.log2((counts[False][tok] + alpha) / totals[False])
            for tok in vocab
        }
        return cls(math.log2(docs[True] / docs[False]), token_bits)

    def log_odds(self, counts: Mapping[str, int]) -> float:
        """Log-odds of the positive class in bits: the prior plus each known token's weight times its count."""
        return self.prior_bits + sum(n * self.token_bits.get(tok, 0.0) for tok, n in counts.items())

    def strongest(self, n: int = 5, positive: bool = True) -> List[str]:
        """The n tokens that push hardest towards (or away from) the positive class."""
        ranked = sorted(self.token_bits.items(), key=lambda item: (-item[1] if positive else item[1], item[0]))
        return [tok for tok, _ in ranked[:n]]
