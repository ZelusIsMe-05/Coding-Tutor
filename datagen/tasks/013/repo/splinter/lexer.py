"""Regex-rule tokenizer: every token kind is a named rule, and rules are tried in precedence order."""

import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, Iterator, List, NamedTuple, Pattern, Tuple


@dataclass(frozen=True)
class Rule:
    """A token kind: its name, the regular expression it matches, and a priority
    that decides which rule is tried first when several could match."""

    name: str
    pattern: str
    priority: int = 50

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError(f"rule name {self.name!r} is not an identifier")
        try:
            compiled = re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(f"rule {self.name!r} has a bad pattern: {exc}") from None
        if compiled.groups:
            raise ValueError(f"rule {self.name!r} may only use non-capturing groups")
        if compiled.match(""):
            raise ValueError(f"rule {self.name!r} matches the empty string")


class Token(NamedTuple):
    text: str
    kind: str
    start: int


DEFAULT_RULES = (
    Rule("url", r"(?:https?://|www\.)\S*[^\s.,;:!?)\]'\"]", 10),
    Rule("email", r"[\w.+-]+@\w+(?:[.-]\w+)*\.[A-Za-z]{2,}", 20),
    Rule("emoticon", r"[:;=][-^]?[)(DPp/|]|<3", 30),
    Rule("number", r"\d+(?:[.,]\d+)*", 40),
    Rule("word", r"\w+(?:['’]\w+)*", 50),
    Rule("punct", r"[^\w\s]", 90),
)


@lru_cache(maxsize=64)
def _compile(rules: Tuple[Rule, ...]) -> Pattern[str]:
    """Join the rules into one alternation of named groups, tried left to right."""
    return re.compile("|".join(f"(?P<{rule.name}>{rule.pattern})" for rule in rules))


class RegexTokenizer:
    """Splits text into typed tokens; at each position the first rule that matches wins."""

    def __init__(self, rules: Iterable[Rule] = DEFAULT_RULES) -> None:
        rules = list(rules)
        names = [rule.name for rule in rules]
        if len(set(names)) != len(names):
            raise ValueError("rule names must be unique")
        self._rules: List[Rule] = sorted(rules, key=self._precedence)

    @staticmethod
    def _precedence(rule: Rule) -> Tuple[int, str]:
        """Sort key for rules: lower priority values are tried first, ties go alphabetically by name."""
        return (rule.priority, rule.name)

    @property
    def rule_names(self) -> Tuple[str, ...]:
        """Names of the installed rules, in the order they are tried."""
        return tuple(rule.name for rule in self._rules)

    def tokens(self, text: str) -> List[Token]:
        """Split text into tokens; text that no rule matches (whitespace) is skipped."""
        pattern = _compile(tuple(self._rules))
        return [Token(m.group(), m.lastgroup, m.start()) for m in pattern.finditer(text)]

    @contextmanager
    def extra_rules(self, *rules: Rule) -> Iterator["RegexTokenizer"]:
        """
        Context manager that temporarily adds rules to the tokenizer and yields the tokenizer itself. While the with block runs, the old and new rules are tried in the tokenizer's usual precedence order, exactly as if they had all been given to the constructor, and a new rule whose name is already installed replaces the installed rule. When the block ends, the rules in place before it are restored, also when the block raises. ValueError is raised on entering the block when no rule is given or when two given rules share a name; the tokenizer is then left unchanged.

        Input-Output Arguments
        :param self: RegexTokenizer. The tokenizer whose rules are extended for the duration of the block.
        :param rules: Rule. The rules to add, each with a name, a pattern and a priority.
        :return: Iterator[RegexTokenizer]. Yields this tokenizer once, with the extra rules installed.
        """
        if not rules:
            raise ValueError("at least one rule is needed")
        names = {rule.name for rule in rules}
        if len(names) != len(rules):
            raise ValueError("the added rules must have distinct names")
        saved = self._rules
        kept = [rule for rule in saved if rule.name not in names]
        self._rules = sorted(kept + list(rules), key=self._precedence)
        try:
            yield self
        finally:
            self._rules = saved

    def words(self, text: str) -> List[str]:
        """The surface forms of the word tokens only."""
        return [token.text for token in self.tokens(text) if token.kind == "word"]

    def kind_counts(self, text: str) -> Dict[str, int]:
        """How many tokens of each kind the text contains."""
        return dict(Counter(token.kind for token in self.tokens(text)))

    def without(self, *names: str) -> "RegexTokenizer":
        """A new tokenizer with the named rules removed; KeyError for a name that is not installed."""
        installed = set(self.rule_names)
        for name in names:
            if name not in installed:
                raise KeyError(name)
        return RegexTokenizer(rule for rule in self._rules if rule.name not in names)
