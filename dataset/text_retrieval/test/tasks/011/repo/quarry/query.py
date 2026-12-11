"""Parsing of search-box queries: plain words, quoted phrases and +/- signs.

    solar "wind power" -coal      ->  SHOULD solar, SHOULD "wind power", MUST_NOT coal
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, List, Set, Tuple

from quarry.errors import EmptyQuery, QuerySyntaxError


class Occur(Enum):
    """How a clause takes part in matching; the value is the sign written before it."""

    MUST = "+"
    SHOULD = ""
    MUST_NOT = "-"

    @property
    def excludes(self) -> bool:
        return self is Occur.MUST_NOT


@dataclass(frozen=True)
class Clause:
    """One word or phrase of a parsed query together with how it must occur."""

    occur: Occur
    terms: Tuple[str, ...]

    @property
    def is_phrase(self) -> bool:
        return len(self.terms) > 1

    def __str__(self) -> str:
        body = " ".join(self.terms)
        if self.is_phrase:
            body = f'"{body}"'
        return f"{self.occur.value}{body}"


def split_query(text: str) -> List[str]:
    """
    Splits a raw search query into the tokens the parser works on, in order of appearance. Words are separated by whitespace, and a double quote also ends a word that runs into it. A double-quoted phrase becomes a single token that keeps its surrounding double quotes, with the whitespace inside it collapsed to single spaces; a phrase that is empty or blank yields no token. A '+' or '-' at the start of a word or phrase is emitted as a token of its own just before it, while a sign followed by whitespace or by the end of the text is dropped; a sign inside a word, as in "e-mail", belongs to the word. A phrase whose closing quote is missing makes the function raise the project's query syntax error, located at the opening quote. Blank text gives an empty list.

    Input-Output Arguments
    :param text: str. The query as typed by the user.
    :return: List[str]. The tokens: signs, words, and phrases wrapped in double quotes.
    """
    tokens: List[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+-":
            if i + 1 < n and not text[i + 1].isspace():
                tokens.append(ch)
            i += 1
            continue
        if ch == '"':
            end = text.find('"', i + 1)
            if end == -1:
                raise QuerySyntaxError("unterminated phrase", i)
            phrase = " ".join(text[i + 1:end].split())
            if phrase:
                tokens.append(f'"{phrase}"')
            i = end + 1
            continue
        start = i
        while i < n and not text[i].isspace() and text[i] != '"':
            i += 1
        tokens.append(text[start:i])
    return tokens


def parse_query(text: str) -> List[Clause]:
    """Turn a query into clauses; a sign applies to the token right after it.

    Raises EmptyQuery when every clause is excluded or there is none.
    """
    clauses: List[Clause] = []
    pending = Occur.SHOULD
    for token in split_query(text):
        if token in ("+", "-"):
            pending = Occur(token)
            continue
        terms = tuple(token.strip('"').lower().split())
        clauses.append(Clause(pending, terms))
        pending = Occur.SHOULD
    if all(clause.occur.excludes for clause in clauses):
        raise EmptyQuery(text)
    return clauses


def terms_by_occur(clauses: List[Clause]) -> Dict[Occur, FrozenSet[str]]:
    """Collect the distinct terms of the clauses under each Occur value."""
    grouped: Dict[Occur, Set[str]] = {occur: set() for occur in Occur}
    for clause in clauses:
        grouped[clause.occur].update(clause.terms)
    return {occur: frozenset(terms) for occur, terms in grouped.items()}


def format_query(clauses: List[Clause]) -> str:
    """Write clauses back as query text that parses to the same clauses."""
    return " ".join(str(clause) for clause in clauses)


def excluded_terms(clauses: List[Clause]) -> FrozenSet[str]:
    """Every term that appears in a MUST_NOT clause."""
    return frozenset(term for clause in clauses if clause.occur.excludes for term in clause.terms)
