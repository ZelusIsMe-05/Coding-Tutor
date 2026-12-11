"""Sentences with one BIO tag per token, and their inline-markup renderings."""

from string import Template
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from spanner.scheme import OUTSIDE, repair_bio, split_tag, validate_bio

MARKUP_STYLES: Dict[str, Template] = {
    "square": Template("[$text|$label]"),
    "xml": Template("<$label>$text</$label>"),
    "plain": Template("$text"),
}

_CLOSERS = frozenset({".", ",", ";", ":", "!", "?", ")", "]", "%", "'s", "n't"})
_OPENERS = frozenset({"(", "[", "$"})


def join_tokens(tokens: Iterable[str]) -> str:
    """Join tokens with single spaces, except that closing punctuation and the clitics 's and n't
    attach to the token before them, and '(', '[' and '$' attach to the token after them."""
    text = ""
    previous: Optional[str] = None
    for token in tokens:
        if previous is not None and token not in _CLOSERS and previous not in _OPENERS:
            text += " "
        text += token
        previous = token
    return text


class LabeledSentence:
    """A tokenized sentence with one BIO tag per token, as produced by a tagger."""

    def __init__(self, tokens: Sequence[str], tags: Sequence[str]) -> None:
        if len(tokens) != len(tags):
            raise ValueError(f"{len(tokens)} tokens but {len(tags)} tags")
        self._tokens: List[str] = list(tokens)
        self._tags: List[str] = list(tags)

    @classmethod
    def from_conll(cls, block: str) -> "LabeledSentence":
        """Read one sentence from 'token<TAB>tag' lines; blank lines are skipped."""
        tokens, tags = [], []
        for number, line in enumerate(block.splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"line {number}: expected 'token<TAB>tag', got {line!r}")
            tokens.append(parts[0])
            tags.append(parts[1].strip())
        return cls(tokens, tags)

    def __len__(self) -> int:
        return len(self._tokens)

    def text(self) -> str:
        """The sentence as plain detokenized text."""
        return join_tokens(self._tokens)

    def repaired(self) -> "LabeledSentence":
        """A copy whose tags were fixed up to follow the BIO scheme."""
        return LabeledSentence(self._tokens, repair_bio(self._tags))

    def bracketed(self, style: str = "square") -> str:
        """
        Renders the sentence as text in which every entity is wrapped in inline markup of the given style. The tags are first checked against the project's BIO rules: a malformed tag, or an inside tag that does not continue an entity of the same label, raises the project's tagging-scheme error, which carries the rule's code and the index of the first offending token. Each entity (a beginning tag plus the inside tags that follow it) is written with the style's template, filled with the entity's tokens and its canonical label, since legacy label names are folded the same way as everywhere else in the project; tokens outside entities are kept as they are. Both the entity text and the whole sentence are joined the way the project detokenizes text, so closing punctuation and clitics get no space before them. Two adjacent beginning tags give two separate entities. An unknown style name raises KeyError.

        Input-Output Arguments
        :param self: LabeledSentence. An instance of the LabeledSentence class that holds the tokens and their BIO tags.
        :param style: str, optional. The name of the markup style to use. Defaults to "square".
        :return: str. The sentence with its entities marked up inline.
        """
        template = MARKUP_STYLES[style]
        validate_bio(self._tags)
        pieces: List[str] = []
        entity: List[str] = []
        label = ""
        for token, tag in zip(self._tokens, self._tags):
            prefix, name = split_tag(tag)
            if prefix != "I" and entity:
                pieces.append(template.substitute(text=join_tokens(entity), label=label))
                entity = []
            if prefix == "O":
                pieces.append(token)
            else:
                entity.append(token)
                label = name
        if entity:
            pieces.append(template.substitute(text=join_tokens(entity), label=label))
        return join_tokens(pieces)

    def spans(self) -> List[Tuple[int, int, str]]:
        """Entity spans as (start, end, canonical label), end exclusive; the tags must be valid BIO."""
        validate_bio(self._tags)
        found: List[Tuple[int, int, str]] = []
        start: Optional[int] = None
        label = ""
        for index, tag in enumerate(self._tags + [OUTSIDE]):
            prefix, name = split_tag(tag)
            if prefix != "I" and start is not None:
                found.append((start, index, label))
                start = None
            if prefix == "B":
                start, label = index, name
        return found

    def pretty(self) -> str:
        """Two aligned columns, token and tag, for eyeballing tagger output."""
        width = max((len(token) for token in self._tokens), default=0)
        return "\n".join(f"{token:<{width}}  {tag}" for token, tag in zip(self._tokens, self._tags))
