"""Raw-text scrubbing that runs before tokenization: quotes, dashes, contractions and web addresses."""

import re
import unicodedata
from string import Template
from typing import Dict, Iterable, Iterator, List, Tuple

_QUOTES = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
})
_DASHES = re.compile(r"\s*[‒–—―]\s*")
_WHITESPACE = re.compile(r"\s+")

# Irregular contractions are looked up whole; everything else is stem + clitic.
_CONTRACTIONS: Dict[str, str] = {
    "can't": "can not",
    "won't": "will not",
    "shan't": "shall not",
    "ain't": "is not",
}
_CLITICS: Dict[str, str] = {
    "n't": " not",
    "'re": " are",
    "'ve": " have",
    "'ll": " will",
    "'d": " would",
    "'m": " am",
}
_CLITIC_RE = re.compile(r"\b(\w+?)(n't|'re|'ve|'ll|'d|'m)\b", re.IGNORECASE)

URL_CANDIDATE = re.compile(
    r"(?<![\w@./-])"                     # start of a token, not inside an e-mail or a path
    r"(?:[a-z][a-z0-9+.-]*://)?"         # optional scheme
    r"[\w-]+(?:\.[\w-]+)+"               # dotted host name
    r"(?::\d{1,5})?"                     # optional port
    r"(?:/(?:\S*[^\s.,;:!?)\]'\"])?)?",  # optional path, never ending in sentence punctuation
    re.IGNORECASE,
)
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_KNOWN_TLDS = frozenset({"com", "org", "net", "edu", "gov", "io", "dev", "uk", "de", "vn"})
_FILE_EXTENSIONS = frozenset({"txt", "md", "py", "csv", "json", "pdf", "png", "jpg", "zip"})

_WORD_OR_MARK = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")
_REPORT_LINE = Template("${label}: $value")


def url_score(candidate: str) -> float:
    """Weigh how much a dotted token looks like a web address.

    A scheme adds 3, a leading 'www.' 2, a known top-level domain 1.5 and a path 0.5;
    a file extension in place of the top-level domain costs 2 and an all-numeric host 1.5.
    """
    score = 0.0
    rest = candidate
    scheme = _SCHEME.match(candidate)
    if scheme:
        score += 3.0
        rest = candidate[scheme.end():]
    host, slash, _ = rest.partition("/")
    host = host.split(":", 1)[0].lower()
    labels = host.split(".")
    if slash:
        score += 0.5
    if host.startswith("www."):
        score += 2.0
    if labels[-1] in _KNOWN_TLDS:
        score += 1.5
    elif labels[-1] in _FILE_EXTENSIONS:
        score -= 2.0
    if all(label.isdigit() for label in labels):
        score -= 1.5
    return score


class Scrubber:
    """Cleans raw text before tokenization and remembers the web addresses it masked."""

    def __init__(self, min_url_score: float = 2.0, url_placeholder: str = "<url_$n>",
                 expand_contractions: bool = True) -> None:
        template = Template(url_placeholder)
        try:
            template.substitute(n=1)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"url_placeholder must use $n and no other field: {url_placeholder!r}") from exc
        self._min_score = min_url_score
        self._url_template = template
        self._expand = expand_contractions

    def __repr__(self) -> str:
        return "{cls}(min_url_score={score:.1f}, url_placeholder={tpl!r})".format(
            cls=type(self).__name__, score=self._min_score, tpl=self._url_template.template)

    def fold_punctuation(self, text: str) -> str:
        """Apply NFKC, turn typographic quotes into ASCII ones and long dashes into ' - '."""
        text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
        return _DASHES.sub(" - ", text)

    def expand_contractions(self, text: str) -> str:
        """Rewrite contractions as separate words ("didn't" -> "did not"), keeping a leading capital."""
        def replace(match: "re.Match[str]") -> str:
            stem, clitic = match.group(1), match.group(2)
            whole = (stem + clitic).lower()
            if whole in _CONTRACTIONS:
                expanded = _CONTRACTIONS[whole]
                return expanded.capitalize() if stem[0].isupper() else expanded
            return stem + _CLITICS[clitic.lower()]

        return _CLITIC_RE.sub(replace, text)

    def mask_urls(self, text: str) -> Tuple[str, Dict[str, str]]:
        """
        Replaces the web addresses in a text with numbered placeholders so that later tokenization cannot break them apart. Every dotted token that the project's URL pattern picks out (with or without a scheme, port or path; trailing sentence punctuation is never part of it) is weighed with the project's URL-likelihood score, and only the tokens whose score reaches this scrubber's minimum are masked, so bare domains, file names, version numbers and abbreviations may stay as they are. Placeholders are rendered from this scrubber's placeholder template and numbered from 1 in order of first appearance; an address that occurs again, spelled exactly the same, reuses its placeholder. A text without addresses comes back unchanged with an empty mapping.

        Input-Output Arguments
        :param self: Scrubber. An instance of the Scrubber class that holds the minimum URL score and the placeholder template.
        :param text: str. The raw text to mask.
        :return: Tuple[str, Dict[str, str]]. The masked text, and a dict from each placeholder to the address it replaced, in numbering order.
        """
        mapping: Dict[str, str] = {}
        assigned: Dict[str, str] = {}

        def replace(match: "re.Match[str]") -> str:
            candidate = match.group(0)
            if url_score(candidate) < self._min_score:
                return candidate
            if candidate in assigned:
                return assigned[candidate]
            placeholder = self._url_template.substitute(n=len(assigned) + 1)
            assigned[candidate] = placeholder
            mapping[placeholder] = candidate
            return placeholder

        masked = URL_CANDIDATE.sub(replace, text)
        return masked, mapping

    def restore(self, text: str, mapping: Dict[str, str]) -> str:
        """Put masked addresses back, longest placeholder first so a short one never clobbers a longer one."""
        for placeholder in sorted(mapping, key=len, reverse=True):
            text = text.replace(placeholder, mapping[placeholder])
        return text

    def clean(self, text: str) -> Tuple[str, Dict[str, str]]:
        """Run the whole pipeline (punctuation, URL masking, contractions, whitespace) on one text."""
        text = self.fold_punctuation(text)
        masked, mapping = self.mask_urls(text)
        if self._expand:
            masked = self.expand_contractions(masked)
        return _WHITESPACE.sub(" ", masked).strip(), mapping

    def tokens(self, text: str) -> List[str]:
        """Clean a text and split it into words, punctuation marks and URL placeholders."""
        cleaned, mapping = self.clean(text)
        if not mapping:
            return _WORD_OR_MARK.findall(cleaned)
        keep = re.compile("|".join(re.escape(p) for p in sorted(mapping, key=len, reverse=True)))
        result: List[str] = []
        position = 0
        for match in keep.finditer(cleaned):
            result.extend(_WORD_OR_MARK.findall(cleaned[position:match.start()]))
            result.append(match.group(0))
            position = match.end()
        result.extend(_WORD_OR_MARK.findall(cleaned[position:]))
        return result

    def report(self, text: str) -> str:
        """Describe what scrubbing did to a text, one aligned 'label: value' line per measure."""
        cleaned, mapping = self.clean(text)
        rows = [
            ("characters", "{} -> {}".format(len(text), len(cleaned))),
            ("urls", str(len(mapping))),
            ("tokens", str(len(self.tokens(text)))),
        ]
        return "\n".join(_REPORT_LINE.substitute(label=f"{label:<10}", value=value) for label, value in rows)


def scrub_lines(lines: Iterable[str], scrubber: "Scrubber | None" = None) -> Iterator[Tuple[int, List[str]]]:
    """Tokenize lines one by one, yielding (line number, tokens) and skipping blank lines."""
    scrubber = scrubber or Scrubber()
    for number, line in enumerate(lines, start=1):
        if line.strip():
            yield number, scrubber.tokens(line)
