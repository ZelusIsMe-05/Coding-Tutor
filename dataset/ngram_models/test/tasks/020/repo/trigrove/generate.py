"""Turning a fitted NgramModel into text: continuations, tables and cloze filling.

Everything here reads text with the same cleaning rules the model was trained with,
and turns model tokens back into readable text for reports and demos.
"""

from string import Template
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from trigrove.cleaning import NUM_TOKEN, clean_tokens
from trigrove.model import BOS, NgramModel

DEFAULT_MAX_WORDS = 12
ROW_FORMAT = "{rank:>2}. {word:<12} {count:>5}"
SUMMARY = Template("$name: order-$order model trained on $sentences sentence(s)")

_ATTACHED = frozenset({"'s"})
_SHOWN_AS = {NUM_TOKEN: "#", BOS: ""}


def detokenize(tokens: Sequence[str]) -> str:
    """Join model tokens into text: possessives attach to the previous word, numbers show as '#'."""
    pieces: List[str] = []
    for token in tokens:
        shown = _SHOWN_AS.get(token, token)
        if not shown:
            continue
        if pieces and token in _ATTACHED:
            pieces[-1] += shown
        else:
            pieces.append(shown)
    return " ".join(pieces)


def describe(model: NgramModel, name: str = "model") -> str:
    """One-line summary of a model for logs."""
    return SUMMARY.substitute(name=name, order=model.order, sentences=len(model))


def greedy_continue(model: NgramModel, prompt: str, max_words: int = DEFAULT_MAX_WORDS) -> List[str]:
    """Extend a prompt with the model's best guesses until it reaches a dead end or loops.

    Returns only the new tokens; generation stops early when an n-gram would repeat.
    """
    if max_words < 0:
        raise ValueError("max_words must not be negative")
    history = clean_tokens(prompt)
    produced: List[str] = []
    seen = set()
    width = model.order - 1
    for _ in range(max_words):
        word = model.best_next(history)
        if word is None:
            break
        gram = tuple(history[-width:]) + (word,)
        if gram in seen:
            break
        seen.add(gram)
        history.append(word)
        produced.append(word)
    return produced


def continuation_table(model: NgramModel, prompt: str, top: int = 5) -> str:
    """Render the words most often seen after the prompt's last tokens as an aligned table."""
    width = model.order - 1
    context = ([BOS] * width + clean_tokens(prompt))[-width:]
    counts = model.followers(context)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top]
    header = f"after {detokenize(context) or '<start>'!r}:"
    if not ranked:
        return f"{header} nothing seen"
    rows = [ROW_FORMAT.format(rank=i, word=word, count=count)
            for i, (word, count) in enumerate(ranked, start=1)]
    return "\n".join([header, *rows])


def hit_rate(model: NgramModel, sentences: Iterable[str]) -> Tuple[int, int]:
    """Count how many tokens the model's best guess gets right, as (hits, total)."""
    hits = total = 0
    for sentence in sentences:
        tokens = clean_tokens(sentence)
        for i, token in enumerate(tokens):
            total += 1
            if model.best_next(tokens[:i]) == token:
                hits += 1
    return hits, total


def hit_rate_report(model: NgramModel, sentences: Iterable[str], label: str = "held-out") -> str:
    """Format the hit rate, e.g. 'held-out: 12/40 tokens guessed (30.0%)'."""
    hits, total = hit_rate(model, sentences)
    share = hits / total if total else 0.0
    return f"{label}: {hits}/{total} tokens guessed ({share:.1%})"


def fill_blanks(model: NgramModel, text: str) -> str:
    """
    Fills the blanks of a cloze text with the model's predictions. Blanks are string.Template placeholders ($name or ${name}), and "$$" stands for a literal dollar sign, which comes out as "$". Blanks are filled from left to right: each one receives the model's predicted next word for all the text that comes before it, read the same way the training text was read, with the blanks before it already filled in. A name used several times is predicted once, at its first occurrence, and that word is reused everywhere. If the model has no prediction for a blank, a KeyError carrying the blank's name is raised.

    Input-Output Arguments
    :param model: NgramModel. A fitted model that predicts the next word after a history of tokens.
    :param text: str. The cloze text with its placeholders.
    :return: str. The text with every placeholder replaced by its predicted word.
    """
    template = Template(text)
    filled: Dict[str, str] = {}
    for match in template.pattern.finditer(text):
        name = match.group("named") or match.group("braced")
        if name is None or name in filled:
            continue
        before = Template(text[:match.start()]).safe_substitute(filled)
        word = model.best_next(clean_tokens(before))
        if word is None:
            raise KeyError(name)
        filled[name] = word
    return template.substitute(filled)


def blank_names(text: str) -> List[str]:
    """List the distinct placeholder names of a cloze text in order of first use."""
    names: List[str] = []
    for match in Template.pattern.finditer(text):
        name = match.group("named") or match.group("braced")
        if name and name not in names:
            names.append(name)
    return names


def fill_each(model: NgramModel, texts: Iterable[str]) -> Dict[str, Optional[str]]:
    """Fill several cloze texts; a text with a blank the model cannot predict maps to None."""
    results: Dict[str, Optional[str]] = {}
    for text in texts:
        try:
            results[text] = fill_blanks(model, text)
        except KeyError:
            results[text] = None
    return results


def cloze_report(model: NgramModel, texts: Iterable[str]) -> str:
    """Show each cloze text next to its filling, one per line, for quick manual review."""
    lines = []
    for text, filled in fill_each(model, texts).items():
        shown = filled if filled is not None else "(no prediction)"
        lines.append(f"{text:<40} -> {shown}")
    return "\n".join(lines)


def sample_prompts(model: NgramModel, starters: Iterable[str], max_words: int = 6) -> List[str]:
    """Greedily continue each starter and return the finished sentences as readable text."""
    sentences = []
    for starter in starters:
        tokens = clean_tokens(starter) + greedy_continue(model, starter, max_words)
        text = detokenize(tokens)
        sentences.append(text[:1].upper() + text[1:] + "." if text else "")
    return sentences
