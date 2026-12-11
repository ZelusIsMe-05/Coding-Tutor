"""Keyword-in-context (KWIC) concordances over a POS-tagged corpus."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import DefaultDict, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from kwicly.tagset import coarse_tag

# A corpus token: (word, fine-grained Penn tag).
TaggedToken = Tuple[str, str]
# A parsed query: (lower-cased word or None for any word, coarse tag or None for any tag).
Query = Tuple[Optional[str], Optional[str]]

WILDCARD = "*"


@dataclass(frozen=True)
class KwicLine:
    """One concordance line: sentence index, left context, matched word, right context."""

    sent_id: int
    left: str
    keyword: str
    right: str

    def render(self, width: int = 30) -> str:
        """Print the line with the keyword aligned in a fixed-width column."""
        return f"{self.left[-width:]:>{width}}  [{self.keyword}]  {self.right[:width]}"


class TaggedCorpus:
    """Tagged sentences plus hit statistics for the concordance queries run on them."""

    def __init__(self, sentences: Iterable[Sequence[TaggedToken]] = ()) -> None:
        self._sentences: List[List[TaggedToken]] = [list(s) for s in sentences]
        # Total concordance lines found so far, keyed by parsed query so spellings are pooled.
        self.query_hits: Counter = Counter()

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> "TaggedCorpus":
        """Read one sentence per line, written as space-separated word/TAG tokens."""
        sentences = []
        for line in lines:
            tokens = []
            for item in line.split():
                word, sep, tag = item.rpartition("/")
                tokens.append((word, tag) if sep else (item, "X"))
            if tokens:
                sentences.append(tokens)
        return cls(sentences)

    def __iter__(self) -> Iterator[List[TaggedToken]]:
        return iter(self._sentences)

    def __len__(self) -> int:
        return len(self._sentences)

    def query_report(self) -> List[Tuple[str, int]]:
        """Queries run so far as ('word/TAG', hits), most hits first, then alphabetically."""
        rows = [(format_query(query), hits) for query, hits in self.query_hits.items()]
        return sorted(rows, key=lambda row: (-row[1], row[0]))


def format_query(query: Query) -> str:
    """Write a parsed query back as 'word/TAG', with '*' for a wildcard part."""
    word, tag = query
    return f"{word or WILDCARD}/{tag or WILDCARD}"


def parse_query(text: str) -> Query:
    """Parse 'word', 'word/TAG' or '*/TAG' into (word, coarse tag): the word is lower-cased,
    the tag is mapped to its coarse class, and a missing or '*' part becomes None."""
    word, _, tag = text.strip().partition("/")
    word = word.strip().lower()
    tag = tag.strip()
    return (
        None if word in ("", WILDCARD) else word,
        None if tag in ("", WILDCARD) else coarse_tag(tag),
    )


def _context(sentence: Sequence[TaggedToken], start: int, stop: int) -> str:
    """Words of sentence[start:stop], with the range clipped to the sentence, joined by spaces
    except that punctuation tokens are glued to the text before them."""
    text = ""
    for word, tag in sentence[max(start, 0):max(stop, 0)]:
        if text and coarse_tag(tag) != "PUNCT":
            text += " "
        text += word
    return text


def concordance(corpus: TaggedCorpus, query: str, window: int = 3) -> List[KwicLine]:
    """
    Builds the keyword-in-context lines for a query such as 'cat', 'cat/NN' or '*/NOUN'. The query is read with the project's query syntax: its word is matched case-insensitively and its tag is compared at the level of coarse word classes, whichever tag set the query is written in. Each matching token yields one line with its sentence index, the matched word as spelled in the corpus, and up to `window` tokens of left and right context from the same sentence, rendered the way the project prints context text. Lines follow corpus order. Every call also adds the number of lines it found to the corpus's query statistics, under the parsed query so that equivalent spellings are pooled; a query without hits is still recorded, with zero. A negative window raises ValueError.

    Input-Output Arguments
    :param corpus: TaggedCorpus. The tagged corpus to search; its query statistics are updated.
    :param query: str. The query text: 'word', 'word/TAG' or '*/TAG'.
    :param window: int, optional. Number of context tokens on each side. Defaults to 3.
    :return: List[KwicLine]. The concordance lines, in corpus order.
    """
    if window < 0:
        raise ValueError("window must not be negative")
    parsed = parse_query(query)
    want_word, want_tag = parsed
    lines: List[KwicLine] = []
    for sent_id, sentence in enumerate(corpus):
        for i, (word, tag) in enumerate(sentence):
            if want_word is not None and word.lower() != want_word:
                continue
            if want_tag is not None and coarse_tag(tag) != want_tag:
                continue
            left = _context(sentence, i - window, i)
            right = _context(sentence, i + 1, i + 1 + window)
            lines.append(KwicLine(sent_id, left, word, right))
    corpus.query_hits[parsed] += len(lines)
    return lines


def tag_profile(corpus: TaggedCorpus, word: str) -> Dict[str, int]:
    """How often each coarse tag is given to a word (case-insensitive) in the corpus."""
    counts: DefaultDict[str, int] = defaultdict(int)
    wanted = word.lower()
    for sentence in corpus:
        for token, tag in sentence:
            if token.lower() == wanted:
                counts[coarse_tag(tag)] += 1
    return dict(counts)


def collocates(lines: Iterable[KwicLine], top: int = 5) -> List[Tuple[str, int]]:
    """Most frequent lower-cased context words across concordance lines."""
    counter: Counter = Counter()
    for line in lines:
        counter.update(w.lower() for w in f"{line.left} {line.right}".split())
    return counter.most_common(top)
