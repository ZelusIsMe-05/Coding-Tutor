"""Rule-based word tokenizer with character offsets, and a few views over its output.

The tokenizer works on scrubbed text (see quillet.cleaning). URLs, numbers and
abbreviations are kept whole, clitics such as "n't" and "'ll" are split off the
word they are attached to, and a run of one punctuation mark is a single token.
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Sequence, Tuple

from quillet.cleaning import scrub
from quillet.formats import SENTENCE_BANNER, SHEET_HEADER, SHEET_ROW, URL_MASK
from quillet.lexicon import CONTRACTION_SUFFIXES, SENTENCE_FINAL, TITLE_ABBREVIATIONS


@dataclass(frozen=True)
class Token:
    """A token form and its half-open character span [start, end) in the scrubbed text."""

    form: str
    start: int
    end: int

    def __len__(self) -> int:
        return self.end - self.start

    def shifted(self, offset: int) -> "Token":
        """The same token with both offsets moved by offset characters."""
        return Token(self.form, self.start + offset, self.end + offset)


# URLs give up trailing punctuation, so "see www.x.org." ends with a separate period.
_URL = r"(?:https?://|www\.)\S+?(?=[.,;:!?)\]]*(?:\s|$))"
_TITLES = "|".join(sorted(TITLE_ABBREVIATIONS, key=len, reverse=True))
_ABBREVIATION = r"(?:[^\W\d_]\.){2,}|\b(?:" + _TITLES + r")\."
_NUMBER = r"\d+(?:[.,]\d+)*"
_WORD = r"[^\W\d_]+(?:'[^\W\d_]+)?"
_PUNCT = r"(?P<mark>[^\w\s])(?P=mark)*"
_TOKEN_RE = re.compile("|".join((_URL, _ABBREVIATION, _NUMBER, _WORD, _PUNCT, r"\S")))
_WORD_RE = re.compile(_WORD)


def _split_clitic(form: str, start: int) -> List[Token]:
    """Split a trailing clitic such as "n't" or "'re" off a word, keeping offsets exact."""
    lower = form.lower()
    for suffix in CONTRACTION_SUFFIXES:
        if lower.endswith(suffix) and len(form) > len(suffix):
            cut = len(form) - len(suffix)
            return [Token(form[:cut], start, start + cut),
                    Token(form[cut:], start + cut, start + len(form))]
    return [Token(form, start, start + len(form))]


def scan(text: str) -> List[Token]:
    """Tokenize already-scrubbed text into Token objects (form, start, end), in order.

    URLs without trailing punctuation, numbers such as "3,500.75" and abbreviations
    stay whole; clitics are split off words; a run of one punctuation mark is one token.
    """
    tokens: List[Token] = []
    for match in _TOKEN_RE.finditer(text):
        form = match.group()
        if "'" in form and _WORD_RE.fullmatch(form):
            tokens.extend(_split_clitic(form, match.start()))
        else:
            tokens.append(Token(form, match.start(), match.end()))
    return tokens


def token_kind(form: str) -> str:
    """Classify a token form as "url", "num", "abbr", "clitic", "punct" or "word"."""
    lower = form.lower()
    if lower.startswith(("http://", "https://", "www.")):
        return "url"
    if lower in CONTRACTION_SUFFIXES:
        return "clitic"
    if form[:1].isdigit():
        return "num"
    if not any(ch.isalnum() for ch in form):
        return "punct"
    if len(form) > 1 and form.endswith("."):
        return "abbr"
    return "word"


def token_forms(text: str) -> List[str]:
    """Scrub and tokenize raw text, returning only the token forms."""
    return [token.form for token in scan(scrub(text))]


def sentence_spans(tokens: Sequence[Token]) -> List[Tuple[int, int]]:
    """Group tokens into sentences, given as (first, stop) index pairs into tokens.

    A sentence ends after a punctuation token made only of ".", "!" or "?";
    trailing tokens without such a mark form a last sentence of their own.
    """
    spans: List[Tuple[int, int]] = []
    first = 0
    for i, token in enumerate(tokens):
        if set(token.form) <= SENTENCE_FINAL:
            spans.append((first, i + 1))
            first = i + 1
    if first < len(tokens):
        spans.append((first, len(tokens)))
    return spans


def kind_counts(text: str) -> Counter:
    """How many tokens of each kind the raw text contains once scrubbed."""
    return Counter(token_kind(token.form) for token in scan(scrub(text)))


def words_only(text: str, lower: bool = True) -> List[str]:
    """Forms of the word tokens of the raw text, lower-cased by default."""
    words = [t.form for t in scan(scrub(text)) if token_kind(t.form) == "word"]
    return [w.lower() for w in words] if lower else words


def type_token_ratio(text: str) -> float:
    """Distinct lower-cased words divided by the number of words; 0.0 without words."""
    words = words_only(text)
    return len(set(words)) / len(words) if words else 0.0


def render_sheet(text: str, doc_id: str, *, mask_urls: bool = False) -> str:
    """
    Renders a raw document as a token sheet for human review: a header line that names the document and gives its token count, followed by one row per token showing its 1-based position, its character span, its kind and its form, all laid out in the project's standard sheet formats. The document is first cleaned with the project's usual pre-tokenization rules and then tokenized the same way as everywhere else in the project, so spans refer to the cleaned text and the count includes split-off clitics and punctuation. When mask_urls is true, the form of every URL token is replaced by the project's link placeholder, while its span and kind stay unchanged. A document with no tokens left after cleaning yields the header alone, with a count of 0. Lines are joined with a newline and there is no trailing newline.

    Input-Output Arguments
    :param text: str. The raw document.
    :param doc_id: str. The identifier printed in the header.
    :param mask_urls: bool, optional. Whether URL forms are replaced by the link placeholder. Defaults to False.
    :return: str. The sheet, header line first.
    """
    tokens = scan(scrub(text))
    lines = [SHEET_HEADER.substitute(doc_id=doc_id, count=len(tokens))]
    for index, token in enumerate(tokens, start=1):
        kind = token_kind(token.form)
        form = URL_MASK if mask_urls and kind == "url" else token.form
        lines.append(SHEET_ROW.format(index=index, start=token.start, end=token.end,
                                      kind=kind, form=form))
    return "\n".join(lines)


def read_sheet(sheet: str) -> List[Tuple[str, Token]]:
    """Parse the rows of a token sheet back into (kind, Token) pairs; comment lines are skipped."""
    rows: List[Tuple[str, Token]] = []
    for line in sheet.splitlines():
        if not line or line.startswith("#"):
            continue
        _index, span, kind, form = line.split("|", 3)
        start, end = (int(part) for part in span.split("-"))
        rows.append((kind, Token(form, start, end)))
    return rows


def _wrap(forms: Iterable[str], width: int) -> Iterator[str]:
    """Greedy line filling: join forms with spaces, breaking before a line exceeds width."""
    line = ""
    for form in forms:
        candidate = f"{line} {form}" if line else form
        if line and len(candidate) > width:
            yield line
            line = form
        else:
            line = candidate
    if line:
        yield line


def pretty_print(text: str, width: int = 72) -> str:
    """A banner line per sentence followed by its token forms, space-separated and wrapped."""
    tokens = scan(scrub(text))
    blocks: List[str] = []
    for number, (first, stop) in enumerate(sentence_spans(tokens), start=1):
        blocks.append(SENTENCE_BANNER.substitute(number=number))
        blocks.extend(_wrap((t.form for t in tokens[first:stop]), width))
    return "\n".join(blocks)
