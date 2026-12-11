"""A tagged corpus stored as flat parallel arrays instead of nested sentence lists."""

from typing import Iterable, List, Sequence, Tuple

from postmark.tagset import UPOS, encode_tag


class FlatCorpus:
    """Tagged sentences kept in three flat lists.

    words[i] and tag_ids[i] describe the i-th token of the whole corpus; tag_ids hold
    positions in tagset.UPOS. bounds holds the cumulative sentence lengths: sentence k
    covers the flat positions from bounds[k - 1] (0 when k == 0) up to bounds[k], exclusive.
    """

    def __init__(self) -> None:
        self.words: List[str] = []
        self.tag_ids: List[int] = []
        self.bounds: List[int] = []

    def add_sentence(self, pairs: Sequence[Tuple[str, str]]) -> int:
        """Append a sentence of (word, tag) pairs and return its sentence index."""
        if not pairs:
            raise ValueError("cannot add an empty sentence")
        ids = [encode_tag(tag) for _, tag in pairs]
        self.words.extend(word for word, _ in pairs)
        self.tag_ids.extend(ids)
        self.bounds.append(len(self.words))
        return len(self.bounds) - 1

    @classmethod
    def from_conll(cls, lines: Iterable[str]) -> "FlatCorpus":
        """Read "word<TAB>tag" lines; a blank line ends a sentence."""
        corpus = cls()
        pending: List[Tuple[str, str]] = []
        for line in lines:
            line = line.strip()
            if not line:
                if pending:
                    corpus.add_sentence(pending)
                    pending = []
                continue
            word, tag = line.split("\t")
            pending.append((word, tag))
        if pending:
            corpus.add_sentence(pending)
        return corpus

    def __len__(self) -> int:
        return len(self.bounds)

    def sentence(self, k: int) -> List[Tuple[str, str]]:
        """Return sentence k as (word, tag) pairs."""
        start = self.bounds[k - 1] if k > 0 else 0
        return [(self.words[i], UPOS[self.tag_ids[i]]) for i in range(start, self.bounds[k])]
