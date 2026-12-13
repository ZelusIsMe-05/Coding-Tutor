"""Binary logistic scoring over bag-of-words features.

Weights are learned in nats (natural-log odds). The compact binary model format
stores them as fixed-point integers so that model files stay byte-compatible
with the legacy C scorer.
"""

import math
import struct
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from bagpipe.features import bag_of_words, binarize

_NATS_PER_BAN = math.log(10.0)
_INT32_MIN, _INT32_MAX = -(2 ** 31), 2 ** 31 - 1
_MAX_FEATURES = 0xFFFF


def sigmoid(z: float) -> float:
    """Numerically stable logistic function."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def log_loss(probability: float, label: int, eps: float = 1e-12) -> float:
    """Binary cross-entropy of one prediction, with the probability clipped away from 0 and 1."""
    p = min(max(probability, eps), 1.0 - eps)
    return -math.log(p) if label == 1 else -math.log(1.0 - p)


class LogisticScorer:
    """Binary logistic model whose weights are keyed by bag-of-words feature names."""

    def __init__(self, bias: float = 0.0, weights: Optional[Mapping[str, float]] = None,
                 learning_rate: float = 0.1, l2: float = 0.0, binary: bool = False) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        self.bias = float(bias)
        self.weights: Dict[str, float] = {name: float(w) for name, w in (weights or {}).items()}
        self.learning_rate = learning_rate
        self.l2 = l2
        self.binary = binary

    def __repr__(self) -> str:
        return f"LogisticScorer(bias={self.bias:.4f}, features={len(self.weights)})"

    # -- storage units -------------------------------------------------------

    def _to_millibans(self, nats: float) -> int:
        """Convert a weight in nats to whole millibans (1 ban = ln 10 nats).

        Rounds half away from zero and clamps to the signed 32-bit range.
        """
        scaled = nats * 1000.0 / _NATS_PER_BAN
        units = int(math.floor(abs(scaled) + 0.5))
        if scaled < 0:
            units = -units
        return max(_INT32_MIN, min(_INT32_MAX, units))

    def _from_millibans(self, units: int) -> float:
        """Convert a stored weight from millibans back to nats (multiply by ln 10 / 1000)."""
        return units * _NATS_PER_BAN / 1000.0

    # -- scoring ---------------------------------------------------------------

    def features(self, text: str) -> Dict[str, int]:
        """Bag-of-words features of a text, as presence flags when the scorer is binary."""
        bag = bag_of_words(text)
        return binarize(bag) if self.binary else dict(bag)

    def margin(self, features: Mapping[str, float]) -> float:
        """Raw log-odds of the positive class; unknown features contribute nothing."""
        return self.bias + sum(self.weights.get(f, 0.0) * v for f, v in features.items())

    def predict_proba(self, text: str) -> float:
        """Probability that the text belongs to the positive class."""
        return sigmoid(self.margin(self.features(text)))

    def predict(self, text: str, threshold: float = 0.5) -> int:
        """1 if the positive-class probability reaches the threshold, else 0."""
        return int(self.predict_proba(text) >= threshold)

    def update(self, text: str, label: int) -> float:
        """Take one SGD step on a labelled text and return the log loss before the step."""
        if label not in (0, 1):
            raise ValueError("label must be 0 or 1")
        feats = self.features(text)
        p = sigmoid(self.margin(feats))
        grad = p - label
        self.bias -= self.learning_rate * grad
        for feature, value in feats.items():
            w = self.weights.get(feature, 0.0)
            self.weights[feature] = w - self.learning_rate * (grad * value + self.l2 * w)
        return log_loss(p, label)

    def fit(self, texts: Sequence[str], labels: Sequence[int], epochs: int = 5) -> List[float]:
        """Train for some epochs in the given order; returns the mean loss of each epoch."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels differ in length")
        history = []
        for _ in range(epochs):
            losses = [self.update(text, label) for text, label in zip(texts, labels)]
            history.append(sum(losses) / len(losses) if losses else 0.0)
        return history

    # -- compact binary model format ---------------------------------------

    def to_bytes(self) -> bytes:
        """Serialize the bias and the weights, features in sorted order, in the compact model format."""
        if len(self.weights) > _MAX_FEATURES:
            raise ValueError(f"cannot store more than {_MAX_FEATURES} features")
        parts = [struct.pack("<Hi", len(self.weights), self._to_millibans(self.bias))]
        for name in sorted(self.weights):
            encoded = name.encode("utf-8")
            if len(encoded) > 255:
                raise ValueError(f"feature name too long to store: {name[:20]!r}")
            parts.append(struct.pack("<B", len(encoded)))
            parts.append(encoded)
            parts.append(struct.pack("<i", self._to_millibans(self.weights[name])))
        return b"".join(parts)

    def decode_weights(self, blob: bytes) -> Tuple[float, Dict[str, float]]:
        """
        Decodes a blob in the scorer's compact binary model format and returns its bias and weights converted back to nats, without changing the scorer. The blob is little-endian: an unsigned 16-bit feature count and the signed 32-bit bias, then one record per feature made of the feature name in UTF-8, prefixed by its length in bytes as one unsigned byte, followed by the signed 32-bit weight. The bias and the weights are stored as integers in the scorer's fixed-point storage unit. Features are returned in the order they appear in the blob. A blob that ends before its last record is complete, has bytes left over after it, or stores the same feature twice raises ValueError.

        Input-Output Arguments
        :param self: LogisticScorer. The scorer whose storage unit is used for the conversion.
        :param blob: bytes. The encoded model, as written by the scorer.
        :return: Tuple[float, Dict[str, float]]. The bias and a dict from feature name to weight, both in nats.
        """
        weights: Dict[str, float] = {}
        try:
            count, raw_bias = struct.unpack_from("<Hi", blob, 0)
            offset = struct.calcsize("<Hi")
            for _ in range(count):
                (size,) = struct.unpack_from("<B", blob, offset)
                offset += 1
                if offset + size > len(blob):
                    raise ValueError("weight blob ends inside a feature name")
                name = blob[offset:offset + size].decode("utf-8")
                offset += size
                (raw_weight,) = struct.unpack_from("<i", blob, offset)
                offset += 4
                if name in weights:
                    raise ValueError(f"feature {name!r} is stored twice")
                weights[name] = self._from_millibans(raw_weight)
        except struct.error as exc:
            raise ValueError("weight blob is truncated") from exc
        if offset != len(blob):
            raise ValueError(f"{len(blob) - offset} unexpected bytes after the last record")
        return self._from_millibans(raw_bias), weights

    @classmethod
    def from_bytes(cls, blob: bytes, **options) -> "LogisticScorer":
        """Build a scorer from a blob written by to_bytes; options go to the constructor."""
        scorer = cls(**options)
        scorer.bias, scorer.weights = scorer.decode_weights(blob)
        return scorer

    def top_features(self, n: int = 10, positive: bool = True) -> List[Tuple[str, float]]:
        """The n features pushing hardest toward (or away from) the positive class, ties alphabetical."""
        sign = -1.0 if positive else 1.0
        ranked = sorted(self.weights.items(), key=lambda item: (sign * item[1], item[0]))
        return ranked[:n]

    def prune(self, min_abs: float) -> int:
        """Drop the weights whose magnitude is below min_abs; returns how many were removed."""
        doomed = [feature for feature, w in self.weights.items() if abs(w) < min_abs]
        for feature in doomed:
            del self.weights[feature]
        return len(doomed)
