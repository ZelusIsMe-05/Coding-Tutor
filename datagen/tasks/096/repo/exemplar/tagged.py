"""Streaming reader for word/TAG corpora, and tools that pull examples and figures out of them."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Pattern, Set, Tuple, Union

Token = Tuple[str, str]

_TOKEN = re.compile(r"^(?P<word>\S+)/(?P<tag>[^/\s]+)$")
_SKIPPED_LINE = re.compile(r"^\s*(?:#.*)?$")


class CorpusFormatError(ValueError):
    """Raised when a token in the corpus is not written as word/TAG."""

    def __init__(self, line_no: int, token: str) -> None:
        super().__init__(f"line {line_no}: malformed token {token!r}")
        self.line_no = line_no
        self.token = token


def parse_token(token: str, line_no: int = 0) -> Token:
    """Split "word/TAG" at its last slash and upper-case the tag; "1/2/cd" gives ("1/2", "CD")."""
    match = _TOKEN.match(token)
    if match is None:
        raise CorpusFormatError(line_no, token)
    return match.group("word"), match.group("tag").upper()


class TaggedReader:
    """Reads a word/TAG corpus one sentence (one line) at a time.

    Blank lines and lines starting with '#' are skipped. The reader remembers
    where it stopped, so reading can be spread over several calls.
    """

    def __init__(self, text: str, tag_map: Optional[Dict[str, str]] = None) -> None:
        self._lines = text.splitlines()
        self._cursor = 0
        self._tag_map = {fine.upper(): coarse for fine, coarse in (tag_map or {}).items()}
        self.sentences_read = 0

    @property
    def position(self) -> int:
        """Number of lines consumed so far, skipped lines included."""
        return self._cursor

    @property
    def exhausted(self) -> bool:
        """True when no sentence is left after the current position."""
        return all(_SKIPPED_LINE.match(line) for line in self._lines[self._cursor:])

    def next_sentence(self) -> Optional[List[Token]]:
        """Return the next sentence as (word, TAG) pairs and move past it; None at the end.

        Tags are upper-cased and then renamed through the reader's tag map. Skipped
        lines are consumed on the way, and each returned sentence adds 1 to sentences_read.
        """
        while self._cursor < len(self._lines):
            line = self._lines[self._cursor]
            self._cursor += 1
            if _SKIPPED_LINE.match(line):
                continue
            pairs = [parse_token(token, self._cursor) for token in line.split()]
            self.sentences_read += 1
            return [(word, self._tag_map.get(tag, tag)) for word, tag in pairs]
        return None

    def skip(self, count: int) -> int:
        """Read past up to count sentences without returning them; returns how many were skipped."""
        skipped = 0
        while skipped < count and self.next_sentence() is not None:
            skipped += 1
        return skipped

    def rewind(self) -> None:
        """Go back to the first line and reset the sentence counter."""
        self._cursor = 0
        self.sentences_read = 0


def collect_examples(reader: TaggedReader, pattern: Union[str, Pattern[str]], limit: int = 5) -> List[str]:
    """
    Pulls example sentences that match a tagged-text query out of a corpus stream. Sentences are taken one at a time from wherever the reader currently stands. Each sentence is written as tagged text, every token as word/TAG with the tag exactly as the reader reports it and the tokens separated by single spaces, and the sentence is an example when `pattern` is found anywhere in that text. Reading stops right after the sentence that completes the collection, so that a later call goes on with the following sentence; when the corpus runs out, fewer examples are returned. Examples are returned as plain text: the words only, separated by single spaces.

    Input-Output Arguments
    :param reader: TaggedReader. The corpus stream; it is moved past every sentence examined.
    :param pattern: Union[str, Pattern[str]]. The query, a regular expression or its source, searched in the tagged text of each sentence.
    :param limit: int, optional. The number of examples wanted. Must be at least 1, otherwise ValueError is raised before anything is read. Defaults to 5.
    :return: List[str]. The plain text of the example sentences, in corpus order.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    query = re.compile(pattern)
    examples: List[str] = []
    while len(examples) < limit:
        sentence = reader.next_sentence()
        if sentence is None:
            break
        tagged = " ".join(f"{word}/{tag}" for word, tag in sentence)
        if query.search(tagged):
            examples.append(" ".join(word for word, _ in sentence))
    return examples


def tag_counts(reader: TaggedReader) -> Counter:
    """Count the tags of every sentence left in the reader."""
    counts: Counter = Counter()
    sentence = reader.next_sentence()
    while sentence is not None:
        counts.update(tag for _, tag in sentence)
        sentence = reader.next_sentence()
    return counts


def ambiguous_words(reader: TaggedReader, min_tags: int = 2) -> Dict[str, List[str]]:
    """Lower-cased words seen with at least min_tags different tags, each with its sorted tags."""
    seen: Dict[str, Set[str]] = defaultdict(set)
    sentence = reader.next_sentence()
    while sentence is not None:
        for word, tag in sentence:
            seen[word.lower()].add(tag)
        sentence = reader.next_sentence()
    return {word: sorted(tags) for word, tags in sorted(seen.items()) if len(tags) >= min_tags}


@dataclass
class CorpusSummary:
    """Size figures of a corpus, as printed on the project's corpus cards."""

    sentences: int = 0
    tokens: int = 0
    tags: Counter = field(default_factory=Counter)

    @property
    def mean_length(self) -> float:
        """Average sentence length in tokens."""
        return self.tokens / self.sentences if self.sentences else 0.0

    def card(self) -> str:
        """Format the figures as a one-line corpus card."""
        top = ", ".join(f"{tag} {n}" for tag, n in self.tags.most_common(3))
        return (f"{self.sentences} sentences, {self.tokens} tokens "
                f"({self.mean_length:.1f} per sentence); top tags: {top}")


def summarize(text: str, tag_map: Optional[Dict[str, str]] = None) -> CorpusSummary:
    """Read a whole corpus and collect its size figures."""
    reader = TaggedReader(text, tag_map)
    summary = CorpusSummary()
    sentence = reader.next_sentence()
    while sentence is not None:
        summary.sentences += 1
        summary.tokens += len(sentence)
        summary.tags.update(tag for _, tag in sentence)
        sentence = reader.next_sentence()
    return summary


def split_by_tag(text: str, tag: str, tag_map: Optional[Dict[str, str]] = None) -> Tuple[List[str], List[str]]:
    """Separate the plain-text sentences of a corpus into those that use a tag and those that do not."""
    reader = TaggedReader(text, tag_map)
    wanted = tag.upper()
    with_tag: List[str] = []
    without_tag: List[str] = []
    sentence = reader.next_sentence()
    while sentence is not None:
        plain = " ".join(word for word, _ in sentence)
        (with_tag if any(t == wanted for _, t in sentence) else without_tag).append(plain)
        sentence = reader.next_sentence()
    return with_tag, without_tag
