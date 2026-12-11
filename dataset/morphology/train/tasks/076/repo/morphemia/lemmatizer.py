"""Suffix-rewrite lemmatizer whose rules are learned from annotated (form, lemma, tag) examples."""

from os.path import commonprefix
from typing import Collection, Dict, FrozenSet, Iterable, List, Tuple

# (ending stripped from the inflected form, string appended to obtain the lemma)
Rule = Tuple[str, str]
Example = Tuple[str, str, str]


class SuffixLemmatizer:
    """Turns inflected forms into lemmas with ranked suffix rules, one rule list per tag."""

    def __init__(self, min_stem: int = 2) -> None:
        if min_stem < 1:
            raise ValueError("min_stem must be at least 1")
        self._min_stem = min_stem
        self._rules: Dict[str, List[Rule]] = {}

    @property
    def tags(self) -> FrozenSet[str]:
        """Tags for which at least one rule is known."""
        return frozenset({tag for tag, rules in self._rules.items() if rules})

    def _rule_key(self, rule: Rule, support: Collection[str]) -> Tuple[int, int, str, str]:
        """Ranking used for rules everywhere: more distinct supporting lemmas first, then the
        longer stripped ending (longest match wins), then alphabetical by ending and replacement."""
        strip, add = rule
        return (-len(support), -len(strip), strip, add)

    def add_rule(self, tag: str, strip: str, add: str = "") -> None:
        """Append a hand-written rule after the rules already known for `tag`."""
        rules = self._rules.setdefault(tag, [])
        if (strip, add) not in rules:
            rules.append((strip, add))

    def induce_rules(self, examples: Iterable[Tuple[str, str, str]],
                     min_support: int = 1) -> Dict[str, List[Tuple[str, str]]]:
        """
        Learns ranked suffix-rewrite rules from annotated examples. Each example is a (form, lemma, tag) triple. Form and lemma are compared case-insensitively, and the rule they teach is what is left of each after their longest common prefix: the ending to strip from the form and the string to append to obtain the lemma. Examples whose form equals their lemma teach nothing and are ignored. The support of a rule within a tag is the set of distinct lemmas it was learned from; rules supported by fewer than min_support lemmas are dropped, and a tag left without rules does not appear in the result. Within each tag the rules are listed best first, in the ranking the lemmatizer uses for rules everywhere. A min_support below 1 raises ValueError.

        Input-Output Arguments
        :param self: SuffixLemmatizer. The lemmatizer whose rule ranking is applied.
        :param examples: Iterable[Tuple[str, str, str]]. The annotated (form, lemma, tag) triples, possibly with repeats.
        :param min_support: int, optional. The minimum number of distinct lemmas a rule needs to be kept. Defaults to 1.
        :return: Dict[str, List[Tuple[str, str]]]. For each tag, its (stripped ending, appended string) rules, best first.
        """
        if min_support < 1:
            raise ValueError("min_support must be at least 1")
        support: Dict[str, Dict[Tuple[str, str], set]] = {}
        for form, lemma, tag in examples:
            form, lemma = form.lower(), lemma.lower()
            if form == lemma:
                continue
            stem_len = len(commonprefix([form, lemma]))
            rule = (form[stem_len:], lemma[stem_len:])
            support.setdefault(tag, {}).setdefault(rule, set()).add(lemma)
        ranked: Dict[str, List[Tuple[str, str]]] = {}
        for tag, by_rule in support.items():
            kept = {rule: lemmas for rule, lemmas in by_rule.items() if len(lemmas) >= min_support}
            if kept:
                ranked[tag] = sorted(kept, key=lambda rule: self._rule_key(rule, kept[rule]))
        return ranked

    def fit(self, examples: Iterable[Example], min_support: int = 1) -> "SuffixLemmatizer":
        """Replace the current rules with rules learned from `examples`; returns self for chaining."""
        self._rules = self.induce_rules(examples, min_support)
        return self

    def lemmatize(self, form: str, tag: str) -> str:
        """Apply the first rule of `tag` that matches and leaves a stem of at least min_stem letters."""
        word = form.lower()
        for strip, add in self._rules.get(tag, []):
            if word.endswith(strip) and len(word) - len(strip) >= self._min_stem:
                return word[:len(word) - len(strip)] + add
        return word

    def accuracy(self, examples: Iterable[Example]) -> float:
        """Share of examples whose lemma is reproduced exactly (0.0 for no examples)."""
        results = [self.lemmatize(form, tag) == lemma.lower() for form, lemma, tag in examples]
        return sum(results) / len(results) if results else 0.0

    def rule_table(self) -> Dict[str, Dict[str, str]]:
        """Human-readable view of the rules, e.g. {"PAST": {"-ied": "+y"}}, in ranking order."""
        return {tag: {f"-{strip}": f"+{add}" for strip, add in rules}
                for tag, rules in self._rules.items()}
