"""Table-driven detokenization.

Every token in the attachment table carries a pair of flags stored as
``(glue_left, glue_right)``: ``glue_left`` means the token sticks to whatever
comes before it, ``glue_right`` means it sticks to whatever comes after it.
Tokens missing from the table stick to nothing.

A spec is plain text with one rule per line: a flag code followed by the
tokens it applies to. ``<`` sticks to the left, ``>`` sticks to the right and
``<>`` sticks to both sides. Later lines override earlier ones.
"""

from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

Attachment = Tuple[bool, bool]

DEFAULT_SPEC = """
<  . , ; : ! ? ... % ) ] } 's n't 're 've 'll 'd 'm
>  ( [ { $ # @
<> - /
"""

_FLAG_CODES: Dict[str, Attachment] = {
    "<": (True, False),
    ">": (False, True),
    "<>": (True, True),
}

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


class Detokenizer:
    """Joins tokens with single spaces except where the attachment table says not to."""

    def __init__(self, table: Mapping[str, Attachment]) -> None:
        self._table: Dict[str, Attachment] = {self._key(token): flags for token, flags in table.items()}

    @classmethod
    def from_spec(cls, spec: str) -> "Detokenizer":
        """Build a detokenizer from spec text (see the module docstring)."""
        return cls(cls._parse_spec(spec))

    @classmethod
    def default(cls) -> "Detokenizer":
        """Build a detokenizer with the project's standard English attachment rules."""
        return cls.from_spec(DEFAULT_SPEC)

    @staticmethod
    def _key(token: str) -> str:
        """Lookup key of a token: case-folded, with curly and modifier apostrophes straightened."""
        return token.casefold().translate(_APOSTROPHES)

    @staticmethod
    def _parse_flags(code: str) -> Attachment:
        """Translate a flag code such as '<' or '<>' into its (glue_left, glue_right) pair."""
        try:
            return _FLAG_CODES[code]
        except KeyError:
            raise ValueError(f"unknown attachment code {code!r}") from None

    @classmethod
    def _parse_spec(cls, spec: str) -> Dict[str, Attachment]:
        """Read spec lines into a token -> (glue_left, glue_right) mapping."""
        table: Dict[str, Attachment] = {}
        for line in spec.splitlines():
            fields = line.split()
            if not fields:
                continue
            flags = cls._parse_flags(fields[0])
            for token in fields[1:]:
                table[token] = flags
        return table

    def __contains__(self, token: str) -> bool:
        return self._key(token) in self._table

    def detokenize(self, tokens: Sequence[str]) -> str:
        """
        Joins a sequence of tokens back into running text. Two neighbouring tokens are separated by one space unless the left one sticks to what follows it or the right one sticks to what precedes it, as recorded in this detokenizer's attachment table. Tokens are looked up the same way the table was built, so capitalisation and curly apostrophes do not matter, while the output keeps every token exactly as given. Tokens absent from the table stick to nothing. The first token is never preceded by a space, and an empty sequence gives an empty string.

        Input-Output Arguments
        :param self: Detokenizer. The detokenizer whose attachment table decides where spaces go.
        :param tokens: Sequence[str]. The tokens to join, in text order.
        :return: str. The joined text.
        """
        pieces: List[str] = []
        glue_next = True
        for token in tokens:
            glue_left, glue_right = self._table.get(self._key(token), (False, False))
            if pieces and not (glue_left or glue_next):
                pieces.append(" ")
            pieces.append(token)
            glue_next = glue_right
        return "".join(pieces)

    def detokenize_lines(self, sentences: Iterable[Sequence[str]]) -> str:
        """Detokenize each tokenized sentence and put one sentence per line."""
        return "\n".join(self.detokenize(sentence) for sentence in sentences)

    def extended(self, spec: str) -> "Detokenizer":
        """Return a new detokenizer with the spec's rules added on top of this one's."""
        table = dict(self._table)
        table.update(self._parse_spec(spec))
        return type(self)(table)
