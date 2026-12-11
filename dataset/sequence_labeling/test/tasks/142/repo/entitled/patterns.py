"""Regex rules that find entity mentions and encode them as BIO or BILOU chunk tags."""

import re
from typing import Iterable, List, Pattern, Sequence, Tuple

Token = Tuple[str, int, int]           # text, start offset, end offset
Candidate = Tuple[int, int, int, str]  # first token, stop token, rule index, label

SCHEMES = ("BIO", "BILOU")
_TOKEN_RE = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")
_LABEL_RE = re.compile(r"[A-Z][A-Z0-9_]*")


def _match_order(candidate: Candidate) -> Tuple[int, int, int]:
    """Preference among competing matches: most tokens first, then earliest start, then earliest-added rule."""
    first, stop, rule_index, _label = candidate
    return (first - stop, first, rule_index)


def spans_from_tags(tags: Sequence[str]) -> List[Tuple[int, int, str]]:
    """Recover (first, stop, label) token spans from BIO or BILOU tags; a stray I- or L- tag opens a span."""
    spans: List[Tuple[int, int, str]] = []
    start, label = None, ""
    for index, tag in enumerate(list(tags) + ["O"]):
        prefix, _, kind = tag.partition("-")
        if start is not None and (prefix not in ("I", "L") or kind != label):
            spans.append((start, index, label))
            start = None
        if prefix in ("B", "U") or (prefix in ("I", "L") and start is None):
            start, label = index, kind
        if prefix in ("L", "U"):
            spans.append((start, index + 1, label))
            start = None
    return spans


class PatternChunker:
    """Finds entity mentions with regex rules and encodes them as chunk tags over word tokens."""

    def __init__(self, scheme: str = "BIO", ignore_case: bool = False) -> None:
        if scheme not in SCHEMES:
            raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
        self.scheme = scheme
        self._flags = re.IGNORECASE if ignore_case else 0
        self._rules: List[Tuple[str, Pattern[str]]] = []

    def add_rule(self, label: str, pattern: str) -> "PatternChunker":
        """Register a regex for an entity label and return the chunker, so calls can be chained."""
        if not _LABEL_RE.fullmatch(label):
            raise ValueError(f"labels are upper-case identifiers, got {label!r}")
        self._rules.append((label, re.compile(pattern, self._flags)))
        return self

    def add_names(self, label: str, names: Iterable[str]) -> "PatternChunker":
        """Register a rule that matches any of the given names as whole words, longer names first."""
        alternatives = sorted({re.escape(name) for name in names}, key=lambda s: (-len(s), s))
        if not alternatives:
            raise ValueError("add_names needs at least one name")
        return self.add_rule(label, r"\b(?:" + "|".join(alternatives) + r")\b")

    def _tokenize(self, text: str) -> List[Token]:
        """Split text into word and punctuation tokens, keeping each token's character offsets."""
        return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]

    def _encode_span(self, label: str, length: int) -> List[str]:
        """Chunk tags for a mention of `length` tokens in the chunker's tag scheme."""
        if self.scheme == "BILOU":
            if length == 1:
                return [f"U-{label}"]
            return [f"B-{label}"] + [f"I-{label}"] * (length - 2) + [f"L-{label}"]
        return [f"B-{label}"] + [f"I-{label}"] * (length - 1)

    def chunk_tags(self, text: str) -> List[Tuple[str, str]]:
        """
        Finds entity mentions in the text with the chunker's rules and returns every token of the text paired with its chunk tag, written in the chunker's tag scheme. A non-empty rule match counts only if it starts where a token starts and ends where a token ends; matches that cut through a token are ignored. When counted matches overlap, they are considered one at a time in the chunker's order of preference for competing matches, and a match is dropped if it shares a token with a match accepted before it. Tokens outside every accepted match are tagged "O". Empty text gives an empty list.

        Input-Output Arguments
        :param self: PatternChunker. The chunker that holds the rules and the tag scheme.
        :param text: str. The raw text to tag.
        :return: List[Tuple[str, str]]. One (token, tag) pair per token, in text order.
        """
        tokens = self._tokenize(text)
        first_at = {start: index for index, (_, start, _) in enumerate(tokens)}
        stop_at = {end: index + 1 for index, (_, _, end) in enumerate(tokens)}
        candidates = []
        for rule_index, (label, pattern) in enumerate(self._rules):
            for match in pattern.finditer(text):
                if match.end() > match.start() and match.start() in first_at and match.end() in stop_at:
                    candidates.append((first_at[match.start()], stop_at[match.end()], rule_index, label))
        tags = ["O"] * len(tokens)
        claimed = [False] * len(tokens)
        for first, stop, _rule_index, label in sorted(candidates, key=_match_order):
            if any(claimed[first:stop]):
                continue
            tags[first:stop] = self._encode_span(label, stop - first)
            claimed[first:stop] = [True] * (stop - first)
        return [(token, tag) for (token, _, _), tag in zip(tokens, tags)]

    def mentions(self, text: str) -> List[Tuple[str, str]]:
        """Return (label, surface text) for every chunk found in the text, in text order."""
        tokens = self._tokenize(text)
        tags = [tag for _, tag in self.chunk_tags(text)]
        return [(label, text[tokens[first][1]:tokens[stop - 1][2]])
                for first, stop, label in spans_from_tags(tags)]

    @property
    def labels(self) -> List[str]:
        """Distinct rule labels in the order their first rule was added."""
        return list(dict.fromkeys(label for label, _ in self._rules))
