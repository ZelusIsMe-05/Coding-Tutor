"""Index terms: the tokens kerf stores for every indexed document."""

import re
from collections import Counter
from typing import Iterable, List

from kerf.settings import MAX_TERM_CHARS, MIN_DOC_FREQ


def is_url_term(term: str) -> bool:
    """True for the host terms that links are turned into."""
    return term.startswith("url:")


def format_term_row(term: str, count: int) -> str:
    """One line of the vocabulary dump: the term left-aligned in a fixed column, then its count."""
    return f"{term:<{MAX_TERM_CHARS}}  {count:>7,d}"


def index_terms(text: str, *, keep_case: bool = False) -> List[str]:
    """
    Splits raw text into the terms stored in the search index. Links and words become terms; everything else (punctuation, symbols, emoji) is dropped. A link starts with "http://" or "https://" and runs up to the next whitespace, not counting a trailing ".", ",", ";", ":", "!", "?" or ")"; it becomes the single term "url:<host>", where the host is the part after "://" up to the first "/", "?" or "#", lower-cased and without a leading "www.". Links are never cut, however long they are. A word is a run of letters and digits that may contain inner apostrophes, so contractions and possessives such as "don't" or "Lee's" stay whole; words are lower-cased unless keep_case is true. A word longer than the project's maximum term length is cut into consecutive pieces of exactly that length, the last piece holding whatever is left. Terms are returned in text order, and text without any word or link gives an empty list.

    Input-Output Arguments
    :param text: str. Raw text such as a message, a title or a comment.
    :param keep_case: bool, optional. Keep the original letter case of words; link terms are always lower-cased. Defaults to False.
    :return: List[str]. The index terms in the order they occur in the text.
    """
    piece_pattern = re.compile(rf".{{1,{MAX_TERM_CHARS}}}")
    terms: List[str] = []
    for match in re.finditer(r"https?://\S*[^\s.,;:!?)]|[^\W_]+(?:'[^\W_]+)*", text):
        token = match.group()
        if token.startswith(("http://", "https://")):
            host = re.split(r"[/?#]", token.split("://", 1)[1], maxsplit=1)[0].lower()
            terms.append(f"url:{host.removeprefix('www.')}")
            continue
        word = token if keep_case else token.lower()
        if len(word) > MAX_TERM_CHARS:
            terms.extend(piece_pattern.findall(word))
        else:
            terms.append(word)
    return terms


def document_frequencies(texts: Iterable[str]) -> Counter:
    """Count, for every term, how many of the texts contain it at least once."""
    frequencies: Counter = Counter()
    for text in texts:
        frequencies.update(set(index_terms(text)))
    return frequencies


def vocabulary_dump(texts: Iterable[str]) -> str:
    """Render the vocabulary file: terms frequent enough to keep, most frequent first."""
    frequencies = document_frequencies(texts)
    ranked = sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))
    return "\n".join(format_term_row(term, n) for term, n in ranked if n >= MIN_DOC_FREQ)


def link_hosts(text: str) -> List[str]:
    """Hosts of every link in the text, in order, as the index stores them."""
    return [term[len("url:"):] for term in index_terms(text) if is_url_term(term)]
