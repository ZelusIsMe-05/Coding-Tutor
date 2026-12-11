"""Cleaning of OCR'd page text (ligatures, quotes, running heads, broken words, whitespace)
and a small tokenizer for the cleaned result."""

import re
import unicodedata
from typing import Iterable, Iterator, List, NamedTuple, Optional

from inkwash.lexicon import Lexicon, join_weight


class Token(NamedTuple):
    """A token of cleaned text with its character offsets and a coarse kind."""

    text: str
    start: int
    end: int
    kind: str  # "word", "number", "url" or "punct"


class LineStats(NamedTuple):
    """What drop_running_heads saw on the last page it processed."""

    total: int
    blank: int
    dropped: int


_LIGATURES = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "ﬆ": "st",
}
_QUOTES = str.maketrans({
    "‘": "'", "’": "'", "‚": "'",
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
})
_PAGE_NUMBER = re.compile(r"^\s*[-–]?\s*(?:\d{1,4}|[ivxlcdm]{1,7})\s*[-–]?\s*$", re.IGNORECASE)
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_TOKEN = re.compile(
    r"(?P<url>(?:https?://|www\.)[^\s<>\"]+[^\s<>\".,;:!?)\]])"
    r"|(?P<number>\d+(?:[.,]\d+)*)"
    r"|(?P<word>[^\W\d_]+(?:['-][^\W\d_]+)*)"
    r"|(?P<punct>[^\w\s])"
)
_CLITIC = re.compile(r"^([^\W\d_]+?)(n't|'(?:s|re|ve|ll|d|m))$", re.IGNORECASE)


class PageCleaner:
    """Turns the raw OCR text of a page into clean running text and tokens."""

    def __init__(self, lexicon: Lexicon, running_heads: Iterable[str] = ()) -> None:
        self._lexicon = lexicon
        self._heads = {self._squash(head).casefold() for head in running_heads}
        self.last_stats: Optional[LineStats] = None

    @classmethod
    def from_texts(cls, texts: Iterable[str], running_heads: Iterable[str] = ()) -> "PageCleaner":
        """Build a cleaner whose lexicon is counted from the given reference texts."""
        return cls(Lexicon.from_texts(texts), running_heads)

    @staticmethod
    def _squash(text: str) -> str:
        """Collapse every whitespace run to one space and strip both ends."""
        return " ".join(text.split())

    def replace_ligatures(self, text: str) -> str:
        """Apply NFC normalization and expand typographic ligatures such as 'fi' into plain letters."""
        text = unicodedata.normalize("NFC", text)
        return "".join(_LIGATURES.get(ch, ch) for ch in text)

    def strip_invisible(self, text: str) -> str:
        """Remove soft hyphens and zero-width spaces left behind by the OCR engine."""
        return text.replace("­", "").replace("​", "")

    def normalize_quotes(self, text: str) -> str:
        """Replace curly, low and angle quotation marks with straight ASCII quotes."""
        return text.translate(_QUOTES)

    def drop_running_heads(self, text: str) -> str:
        """Remove page-number lines and lines equal to a known running head.

        Blank lines are kept so that paragraph breaks survive; counts go to last_stats.
        """
        lines = text.split("\n")
        kept: List[str] = []
        blank = dropped = 0
        for line in lines:
            if not line.strip():
                blank += 1
                kept.append(line)
            elif _PAGE_NUMBER.match(line) or self._squash(line).casefold() in self._heads:
                dropped += 1
            else:
                kept.append(line)
        self.last_stats = LineStats(total=len(lines), blank=blank, dropped=dropped)
        return "\n".join(kept)

    def mend_hyphenation(self, text: str) -> str:
        """
        Repairs words that a typesetter broke across a line end with a hyphen, as found in OCR output of justified print. Wherever a run of letters ends a line with a hyphen and the next line starts with a run of letters (spaces or tabs around the line break are allowed), the line break disappears and the two parts are rejoined. Whether the hyphen itself is kept is decided by the project's weighting for broken words, evaluated against this cleaner's lexicon: the word is written solid unless the weight comes out negative, in which case the hyphen stays (as in "well-known"). Everything else is left untouched, including other line breaks, hyphens that do not end a line, a hyphen followed by a blank line, and breaks next to digits.

        Input-Output Arguments
        :param self: PageCleaner. The cleaner, which holds the lexicon counted from its reference texts.
        :param text: str. Page text that may contain line-end hyphenation.
        :return: str. The text with every broken word rejoined, solid or hyphenated.
        """
        def rejoin(match):
            head, tail = match.group(1), match.group(2)
            if join_weight(head, tail, self._lexicon) < 0:
                return f"{head}-{tail}"
            return head + tail

        return re.sub(r"([^\W\d_]+)-[ \t]*\r?\n[ \t]*([^\W\d_]+)", rejoin, text)

    def collapse_whitespace(self, text: str) -> str:
        """Join the lines of each paragraph with single spaces; paragraphs stay separated by a blank line."""
        paragraphs = _PARAGRAPH_BREAK.split(text)
        return "\n\n".join(self._squash(paragraph) for paragraph in paragraphs if paragraph.strip())

    def clean(self, text: str) -> str:
        """Run the whole cleaning pipeline on one page, in its fixed order."""
        text = self.replace_ligatures(text)
        text = self.strip_invisible(text)
        text = self.normalize_quotes(text)
        text = self.drop_running_heads(text)
        text = self.mend_hyphenation(text)
        return self.collapse_whitespace(text)

    def tokens(self, text: str) -> List[Token]:
        """Tokenize cleaned text; URLs stay whole and English clitics are split off their host word."""
        result: List[Token] = []
        for match in _TOKEN.finditer(text):
            kind = match.lastgroup or "punct"
            if kind == "word":
                result.extend(self._split_clitic(match.group(), match.start()))
            else:
                result.append(Token(match.group(), match.start(), match.end(), kind))
        return result

    @staticmethod
    def _split_clitic(word: str, start: int) -> List[Token]:
        """Split "don't" into "do" + "n't" and "she's" into "she" + "'s"; other words stay whole."""
        found = _CLITIC.match(word)
        if not found:
            return [Token(word, start, start + len(word), "word")]
        host, clitic = found.groups()
        middle = start + len(host)
        return [Token(host, start, middle, "word"), Token(clitic, middle, middle + len(clitic), "word")]

    def words(self, text: str) -> Iterator[str]:
        """Clean a raw page and yield its word tokens, lower-cased."""
        for token in self.tokens(self.clean(text)):
            if token.kind == "word":
                yield token.text.lower()


def clean_pages(cleaner: PageCleaner, pages: Iterable[str]) -> List[str]:
    """Clean several pages with one cleaner and drop the pages that end up empty."""
    cleaned = (cleaner.clean(page) for page in pages)
    return [page for page in cleaned if page]
