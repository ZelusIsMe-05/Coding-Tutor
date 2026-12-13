"""Gazetteer (name list) lookups used to back up a statistical BIO tagger.

A gazetteer maps multi-word phrases such as "New York" to entity labels. Phrases are
compared through ``phrase_key`` so that capitalization and abbreviation periods do not
matter, and every successful lookup is counted so that curators can see which entries
actually fire on real text.
"""

from collections import Counter
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

Chunk = Tuple[int, int, str]


def phrase_key(words: Iterable[str]) -> Tuple[str, ...]:
    """Normalized lookup key of a phrase: every word lower-cased with its periods removed ('U.S.' -> 'us')."""
    return tuple(word.lower().replace(".", "") for word in words)


class Gazetteer:
    """Multi-word name list mapping normalized phrases to entity labels, with usage statistics.

    ``hits`` counts, per normalized phrase, how many lookups have returned that entry.
    Gazetteers support ``+`` (merge), ``==`` and ``<`` / ``<=`` (entry-set inclusion).
    """

    def __init__(self, entries: Optional[Mapping[str, str]] = None) -> None:
        self._entries: Dict[Tuple[str, ...], str] = {}
        self._longest = 0
        self.hits: Counter = Counter()
        for phrase, label in (entries or {}).items():
            self.add(phrase, label)

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> "Gazetteer":
        """Build a gazetteer from 'LABEL<TAB>phrase' lines; blank lines and '#' comments are skipped."""
        gazetteer = cls()
        for number, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            label, sep, phrase = line.partition("\t")
            if not sep or not phrase.strip():
                raise ValueError(f"line {number}: expected 'LABEL<TAB>phrase'")
            gazetteer.add(phrase, label)
        return gazetteer

    def add(self, phrase: str, label: str) -> None:
        """Add or replace an entry; the phrase is split on whitespace and the label upper-cased."""
        key = phrase_key(phrase.split())
        if not key or not label.strip():
            raise ValueError("an entry needs a phrase and a label")
        self._entries[key] = label.strip().upper()
        self._longest = max(self._longest, len(key))

    def longest_match(self, tokens: Sequence[str], start: int,
                      stop: Optional[int] = None) -> Optional[Tuple[int, str]]:
        """Find the longest entry that begins at tokens[start] and ends at or before stop.

        Returns (end, label) with an exclusive end, or None. ``stop`` defaults to the end of
        the tokens. Every successful lookup adds one to ``self.hits`` under the entry's
        normalized phrase, so only look up positions whose match will actually be used.
        """
        limit = len(tokens) if stop is None else min(stop, len(tokens))
        for end in range(min(limit, start + self._longest), start, -1):
            key = phrase_key(tokens[start:end])
            label = self._entries.get(key)
            if label is not None:
                self.hits[" ".join(key)] += 1
                return end, label
        return None

    def most_used(self, n: int = 10) -> List[Tuple[str, int]]:
        """The n entries with the most hits, most used first."""
        return self.hits.most_common(n)

    def reset_hits(self) -> None:
        """Forget all usage statistics."""
        self.hits.clear()

    def __contains__(self, phrase: str) -> bool:
        return phrase_key(phrase.split()) in self._entries

    def __getitem__(self, phrase: str) -> str:
        # Plain inspection: does not touch the usage statistics.
        return self._entries[phrase_key(phrase.split())]

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        for key in sorted(self._entries):
            yield " ".join(key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Gazetteer):
            return NotImplemented
        return self._entries == other._entries

    __hash__ = None  # mutable, so not hashable

    def __le__(self, other: "Gazetteer") -> bool:
        if not isinstance(other, Gazetteer):
            return NotImplemented
        return all(other._entries.get(key) == label for key, label in self._entries.items())

    def __lt__(self, other: "Gazetteer") -> bool:
        if not isinstance(other, Gazetteer):
            return NotImplemented
        return self <= other and self != other

    def __add__(self, other: "Gazetteer") -> "Gazetteer":
        """Merged gazetteer; the right operand's label wins on a shared phrase and hits start at zero."""
        if not isinstance(other, Gazetteer):
            return NotImplemented
        merged = Gazetteer()
        for source in (self, other):
            for key, label in source._entries.items():
                merged._entries[key] = label
                merged._longest = max(merged._longest, len(key))
        return merged

    def __repr__(self) -> str:
        return f"Gazetteer({len(self)} entries)"


def bio_chunks(tags: Sequence[str]) -> List[Chunk]:
    """(start, end, label) of every chunk in a BIO sequence; a stray I- tag opens a new chunk."""
    chunks: List[Chunk] = []
    start, label = 0, None
    for i, tag in enumerate(tags):
        if tag.startswith("I-") and tag[2:] == label:
            continue
        if label is not None:
            chunks.append((start, i, label))
            label = None
        if tag != "O":
            start, label = i, tag[2:]
    if label is not None:
        chunks.append((start, len(tags), label))
    return chunks


def overlay_gazetteer(tokens: Sequence[str], tags: Sequence[str], gazetteer: Gazetteer) -> List[str]:
    """
    Fills the gaps of a model's BIO tagging with entities listed in a gazetteer. Only stretches of tokens tagged "O" are searched. Scanning left to right, at each "O" position the longest gazetteer entry that starts there and ends inside the same stretch of "O" tokens is written as a chunk ("B-<label>" then "I-<label>") using the entry's label, and scanning resumes right after it; positions without a match stay "O". Phrases are compared the way the gazetteer normalizes them. Tokens the model already tagged are never changed and the input list is not modified. The gazetteer keeps usage statistics that grow as its lookups succeed; after the call they must have grown by exactly the chunks written into the result. Raises ValueError when tokens and tags differ in length.

    Input-Output Arguments
    :param tokens: Sequence[str]. The tokens of one sentence.
    :param tags: Sequence[str]. The model's BIO tags, one per token.
    :param gazetteer: Gazetteer. The name list to search.
    :return: List[str]. A new list of BIO tags with the gazetteer chunks added.
    """
    if len(tokens) != len(tags):
        raise ValueError("tokens and tags must have the same length")
    result = list(tags)
    i = 0
    while i < len(tokens):
        if result[i] != "O":
            i += 1
            continue
        stop = i
        while stop < len(tokens) and tags[stop] == "O":
            stop += 1
        match = gazetteer.longest_match(tokens, i, stop)
        if match is None:
            i += 1
            continue
        end, label = match
        result[i] = f"B-{label}"
        for j in range(i + 1, end):
            result[j] = f"I-{label}"
        i = end
    return result


def added_chunks(before: Sequence[str], after: Sequence[str]) -> List[Chunk]:
    """Chunks present in the after tagging but not in the before tagging."""
    old = set(bio_chunks(before))
    return [chunk for chunk in bio_chunks(after) if chunk not in old]


def gazetteer_recall(sentences: Iterable[Tuple[Sequence[str], Sequence[str]]],
                     gazetteer: Gazetteer) -> float:
    """Share of gold chunks whose phrase is listed with the same label (statistics are untouched)."""
    found = total = 0
    for tokens, tags in sentences:
        for start, end, label in bio_chunks(tags):
            total += 1
            phrase = " ".join(tokens[start:end])
            if phrase in gazetteer and gazetteer[phrase] == label:
                found += 1
    return found / total if total else 0.0
