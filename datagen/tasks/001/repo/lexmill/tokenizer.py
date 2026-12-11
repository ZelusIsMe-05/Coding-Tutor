"""Rule-based tokenizer that turns raw text into editor-ready tokens.

Token kinds are declared by small pattern functions registered with the
``token_rule`` decorator. Rules are tried in registration order at every
position, so a URL wins over the word it starts with and a number wins over
a lone digit.
"""

import functools
import re
from collections import Counter
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

from lexmill.clitics import is_clitic, split_contraction
from lexmill.offsets import char_index, utf16_offset
from lexmill.tokens import Token

PatternFactory = Callable[[], str]

_RULES: List[Tuple[str, str]] = []
_SENTENCE_FINAL = frozenset(".!?")
_ABBREVIATIONS = frozenset({"dr", "mr", "mrs", "ms", "prof", "st", "vs", "etc"})
_NO_SPACE_BEFORE = frozenset(".,;:!?)]}%")
_NO_SPACE_AFTER = frozenset("([{$#@")


def token_rule(kind: str) -> Callable[[PatternFactory], PatternFactory]:
    """Register the regex returned by the decorated function as the pattern of one token kind."""

    def register(factory: PatternFactory) -> PatternFactory:
        if any(existing == kind for existing, _ in _RULES):
            raise ValueError(f"token kind {kind!r} is already registered")
        _RULES.append((kind, factory()))
        return factory

    return register


@token_rule("url")
def _url_pattern() -> str:
    """http(s):// or www. addresses; trailing sentence punctuation stays outside."""
    return r"(?:https?://|www\.)\S*[^\s.,;:!?)\]}'\"]"


@token_rule("number")
def _number_pattern() -> str:
    """Integers and decimals with optional thousands separators or clock colons."""
    return r"\d+(?:[.,:]\d+)*"


@token_rule("word")
def _word_pattern() -> str:
    """Runs of letters, possibly joined by straight or typographic apostrophes."""
    return r"[^\W\d_]+(?:['’][^\W\d_]+)*"


@token_rule("symbol")
def _symbol_pattern() -> str:
    """Any other single non-space character: punctuation, emoji, currency signs."""
    return r"\S"


def text_input(method: Callable) -> Callable:
    """Reject non-string input with TypeError before a tokenizer method runs."""

    @functools.wraps(method)
    def wrapper(self, text, *args, **kwargs):
        if not isinstance(text, str):
            raise TypeError(f"expected str, got {type(text).__name__}")
        return method(self, text, *args, **kwargs)

    return wrapper


def registered_kinds() -> Tuple[str, ...]:
    """All token kinds in rule priority order."""
    return tuple(kind for kind, _ in _RULES)


class Tokenizer:
    """Splits raw text into typed tokens whose spans are given in editor offsets."""

    def __init__(self, skip_kinds: Iterable[str] = ()) -> None:
        skip = frozenset(skip_kinds)
        unknown = skip.difference(registered_kinds())
        if unknown:
            raise ValueError(f"unknown token kinds: {sorted(unknown)}")
        self._skip = skip
        self._pattern = re.compile("|".join(f"(?P<{kind}>{regex})" for kind, regex in _RULES))

    def __repr__(self) -> str:
        return f"Tokenizer(skip_kinds={sorted(self._skip)!r})"

    @property
    def kinds(self) -> Tuple[str, ...]:
        """Token kinds this tokenizer emits, in rule priority order."""
        return tuple(kind for kind in registered_kinds() if kind not in self._skip)

    def _scan(self, text: str) -> Iterator[Tuple[str, str, int]]:
        """Yield (kind, surface, char_start) for each rule match in text order, minus skipped kinds."""
        for match in self._pattern.finditer(text):
            if match.lastgroup in self._skip:
                continue
            yield match.lastgroup, match.group(), match.start()

    @text_input
    def tokenize(self, text: str) -> List[Token]:
        """
        Splits raw text into a flat list of typed tokens. The text is scanned left to right with the tokenizer's registered rules (URLs, numbers, words, then any other single character), and the kinds this tokenizer was configured to skip are left out. Word tokens that end in an English contraction, or are a fused form like it, are further split into a stem and a clitic following the project's contraction conventions; both pieces keep the kind of the original word. Every token records its half-open span in the original text, expressed in the offset units of the annotation editor (as every span that leaves the package must be), not in Python string indices. Empty or whitespace-only text gives an empty list.

        Input-Output Arguments
        :param self: Tokenizer. An instance of the Tokenizer class that holds the compiled rules and the kinds to skip.
        :param text: str. The raw text to tokenize.
        :return: List[Token]. The tokens in text order, each with its surface text, start and end offsets, and kind.
        """
        tokens: List[Token] = []
        for kind, chunk, char_start in self._scan(text):
            pieces = split_contraction(chunk) if kind == "word" else [chunk]
            cursor = char_start
            for piece in pieces:
                end = cursor + len(piece)
                tokens.append(Token(piece, utf16_offset(text, cursor), utf16_offset(text, end), kind))
                cursor = end
        return tokens

    @text_input
    def words(self, text: str) -> List[str]:
        """Lower-cased word tokens of text, without the split-off clitics."""
        return [
            token.text.lower()
            for token in self.tokenize(text)
            if token.kind == "word" and not is_clitic(token.text)
        ]

    @text_input
    def kind_counts(self, text: str) -> Counter:
        """How many tokens of each kind text contains."""
        return Counter(token.kind for token in self.tokenize(text))

    @text_input
    def sentences(self, text: str) -> List[List[Token]]:
        """Group the tokens of text into sentences closed by ., ! or ?, ignoring known abbreviations."""
        sentences: List[List[Token]] = []
        current: List[Token] = []
        previous: Optional[Token] = None
        for token in self.tokenize(text):
            current.append(token)
            closes = token.kind == "symbol" and token.text in _SENTENCE_FINAL
            after_abbreviation = (
                previous is not None
                and previous.kind == "word"
                and previous.text.lower() in _ABBREVIATIONS
            )
            if closes and not after_abbreviation:
                sentences.append(current)
                current = []
            previous = token
        if current:
            sentences.append(current)
        return sentences


def surface(text: str, token: Token) -> str:
    """Cut a token's span back out of text, converting editor offsets to string indices."""
    return text[char_index(text, token.start):char_index(text, token.end)]


def join_tokens(tokens: Sequence[Token]) -> str:
    """Rebuild readable text from tokens, attaching punctuation and clitics to their neighbours."""
    parts: List[str] = []
    for i, token in enumerate(tokens):
        if i > 0:
            prev = tokens[i - 1]
            glued = (
                token.start == prev.end
                or token.text in _NO_SPACE_BEFORE
                or prev.text in _NO_SPACE_AFTER
                or is_clitic(token.text)
            )
            if not glued:
                parts.append(" ")
        parts.append(token.text)
    return "".join(parts)


def tokenize_lines(
    lines: Iterable[str], tokenizer: Optional[Tokenizer] = None
) -> Iterator[Tuple[int, List[Token]]]:
    """Tokenize each line on its own, yielding (line_number, tokens) with 1-based numbers."""
    tokenizer = tokenizer or Tokenizer()
    for number, line in enumerate(lines, start=1):
        yield number, tokenizer.tokenize(line.rstrip("\n"))
