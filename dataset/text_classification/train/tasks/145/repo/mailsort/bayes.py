"""Multinomial Naive Bayes classifier with a compact binary label table."""

import math
import struct
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

from mailsort.features import bag_of_words
from mailsort.labels import clean_label, label_order_key


class NaiveBayesClassifier:
    """Multinomial Naive Bayes over bag-of-words counts with additive smoothing."""

    # Wire format of one label record: name length in bytes, then document count.
    _RECORD = struct.Struct(">BH")

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self._alpha = alpha
        self._doc_counts: Counter = Counter()
        self._token_counts: Dict[str, Counter] = defaultdict(Counter)
        self._vocab: set = set()

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "NaiveBayesClassifier":
        """Count documents per label and token occurrences per label."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        for text, raw_label in zip(texts, labels):
            label = clean_label(raw_label)
            bag = bag_of_words(text)
            self._doc_counts[label] += 1
            self._token_counts[label].update(bag)
            self._vocab.update(bag)
        return self

    @property
    def labels(self) -> List[str]:
        """Known labels in first-seen order."""
        return list(self._doc_counts)

    def log_scores(self, text: str) -> Dict[str, float]:
        """Unnormalized log posterior of every label for one document."""
        if not self._doc_counts:
            raise RuntimeError("the classifier has not been fitted")
        bag = bag_of_words(text)
        total_docs = sum(self._doc_counts.values())
        vocab_size = len(self._vocab)
        scores = {}
        for label, n_docs in self._doc_counts.items():
            counts = self._token_counts[label]
            denom = sum(counts.values()) + self._alpha * vocab_size
            score = math.log(n_docs / total_docs)
            for token, freq in bag.items():
                if token in self._vocab:
                    score += freq * math.log((counts[token] + self._alpha) / denom)
            scores[label] = score
        return scores

    def predict(self, text: str) -> str:
        """Return the label with the highest log posterior."""
        scores = self.log_scores(text)
        return max(scores, key=scores.__getitem__)

    def export_label_table(self, min_docs: int = 1) -> bytes:
        """
        Serializes the label table that a deployed model uses to turn label ids back into names. Every exported label becomes one record: a fixed-size header in the classifier's wire format (the byte length of the UTF-8 encoded name and the label's training document count), immediately followed by the UTF-8 bytes of the name. Records are concatenated with no separator. Labels are written in the project's canonical label order, and a label's position in the table is its id. Labels seen in fewer than min_docs training documents are left out. Raises ValueError if min_docs is smaller than 1 or if the classifier has not been fitted.

        Input-Output Arguments
        :param self: NaiveBayesClassifier. A classifier that holds the per-label document counts collected by fit.
        :param min_docs: int, optional. The minimum number of training documents a label needs in order to be exported. Defaults to 1.
        :return: bytes. The packed label table. Empty if no label reaches min_docs.
        """
        if min_docs < 1:
            raise ValueError("min_docs must be at least 1")
        if not self._doc_counts:
            raise ValueError("the classifier has not been fitted")
        kept = [item for item in self._doc_counts.items() if item[1] >= min_docs]
        kept.sort(key=label_order_key)
        chunks = []
        for label, count in kept:
            raw = label.encode("utf-8")
            chunks.append(self._RECORD.pack(len(raw), count))
            chunks.append(raw)
        return b"".join(chunks)

    @staticmethod
    def read_label_table(blob: bytes) -> List[Tuple[int, str, int]]:
        """Decode an exported label table into (label id, name, document count) triples."""
        record = NaiveBayesClassifier._RECORD
        rows: List[Tuple[int, str, int]] = []
        offset = 0
        while offset < len(blob):
            length, count = record.unpack_from(blob, offset)
            offset += record.size
            name = blob[offset:offset + length].decode("utf-8")
            if len(name.encode("utf-8")) != length:
                raise ValueError("truncated label table")
            offset += length
            rows.append((len(rows), name, count))
        return rows

    def label_ids(self, min_docs: int = 1) -> Dict[str, int]:
        """Map every exported label name to its id in the packed table."""
        return {name: label_id for label_id, name, _ in self.read_label_table(self.export_label_table(min_docs))}
