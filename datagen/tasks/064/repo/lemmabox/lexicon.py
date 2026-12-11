"""Bundled base-form lexicon consulted by the lemmatizer."""

from typing import Dict, FrozenSet, List

BASE_FORMS: Dict[str, FrozenSet[str]] = {
    "noun": frozenset({
        "ax", "axe", "berry", "box", "bus", "child", "city", "dog", "glass",
        "goose", "hope", "leaf", "mouse", "wolf",
    }),
    "verb": frozenset({
        "bake", "be", "carry", "go", "hope", "plan", "run", "stop", "study", "walk",
    }),
    "adj": frozenset({"big", "good", "happy", "hot", "large", "tall"}),
}


def is_lemma(form: str, pos: str) -> bool:
    """True if `form` is a listed base form of `pos`.

    Hyphenated compounds count when their last part is listed ("sheep-dog" via "dog").
    Unknown part-of-speech tags list nothing.
    """
    head = form.rsplit("-", 1)[-1]
    return bool(head) and head in BASE_FORMS.get(pos, frozenset())


def lemmas_of(pos: str) -> List[str]:
    """All listed base forms of a part of speech, sorted."""
    return sorted(BASE_FORMS.get(pos, ()))
