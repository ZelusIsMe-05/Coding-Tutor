"""Noise detection for raw social-media text.

Links, @mentions, #hashtags, punctuation runs and shouted words are scored token by token,
so that dense stretches of them can be located and stripped before sentence splitting.
"""

from collections import deque
from typing import Deque, Dict, List, Sequence, Tuple

from shardline.lexer import Token, scan_tokens

# Base weight per token kind; noise_weight adjusts punctuation runs and shouting.
_KIND_WEIGHTS: Dict[str, float] = {"url": 1.0, "tag": 0.5, "punct": 0.25, "word": 0.0}
_RUN_WEIGHT = 0.5
_SHOUT_WEIGHT = 0.25
_SHOUT_MIN_LEN = 3


def noise_weight(token: Token) -> float:
    """Spam weight of one token: links 1.0, mentions and hashtags 0.5, a lone punctuation mark 0.25,
    a run such as '!!!' or '?!' 0.5, an all-capitals word of 3+ characters 0.25, other words 0.0."""
    if token.kind == "punct" and len(token.text) > 1:
        return _RUN_WEIGHT
    if token.kind == "word" and len(token.text) >= _SHOUT_MIN_LEN and token.text.isupper():
        return _SHOUT_WEIGHT
    return _KIND_WEIGHTS[token.kind]


def noise_profile(text: str) -> List[Tuple[str, float]]:
    """Pair every token of the text with its noise weight, in reading order."""
    return [(token.text, noise_weight(token)) for token in scan_tokens(text)]


def noise_ratio(text: str) -> float:
    """Mean noise weight over all tokens of the text; 0.0 when the text has no tokens."""
    tokens = scan_tokens(text)
    if not tokens:
        return 0.0
    return sum(noise_weight(token) for token in tokens) / len(tokens)


def noisy_spans(text: str, width: int = 4, threshold: float = 0.5) -> List[Tuple[int, int]]:
    """
    Finds the stretches of raw text that are dominated by noise such as links, mentions, hashtags, punctuation runs and shouted words. The text is tokenized the same way as everywhere else in the project, and every token receives the project's noise weight. A window of `width` consecutive tokens slides over the tokens one token at a time, and a window is noisy when the mean weight of its tokens is at least `threshold`. Noisy windows that share at least one token are merged into one span. Each span is reported as character offsets into `text`, from the start of its first token to the end of its last token, in reading order. A text with fewer tokens than `width` has no noisy span.

    Input-Output Arguments
    :param text: str. The raw text to scan.
    :param width: int, optional. The number of tokens in the sliding window. Must be at least 1, otherwise a ValueError is raised. Defaults to 4.
    :param threshold: float, optional. The mean token weight from which a window counts as noisy. Defaults to 0.5.
    :return: List[Tuple[int, int]]. The (start, end) character offsets of the noisy spans, so that text[start:end] is the noisy stretch. Empty if nothing is noisy.
    """
    if width < 1:
        raise ValueError("width must be at least 1")
    tokens = scan_tokens(text)
    window: Deque[float] = deque()
    total = 0.0
    runs: List[List[int]] = []
    for index, token in enumerate(tokens):
        if len(window) == width:
            total -= window.popleft()
        weight = noise_weight(token)
        window.append(weight)
        total += weight
        if len(window) < width or total / width < threshold:
            continue
        first = index - width + 1
        if runs and first <= runs[-1][1]:
            runs[-1][1] = index
        else:
            runs.append([first, index])
    return [(tokens[first].start, tokens[last].end) for first, last in runs]


def strip_noise(text: str, width: int = 4, threshold: float = 0.5) -> str:
    """Remove every noisy span from the text and collapse the whitespace left behind."""
    kept: List[str] = []
    cursor = 0
    for start, end in noisy_spans(text, width, threshold):
        kept.append(text[cursor:start])
        cursor = end
    kept.append(text[cursor:])
    return " ".join("".join(kept).split())


def noise_summary(texts: Sequence[str], width: int = 4, threshold: float = 0.5) -> Dict[str, float]:
    """Share of texts that contain at least one noisy span, and the mean noise ratio over all texts."""
    if not texts:
        return {"flagged": 0.0, "mean_ratio": 0.0}
    flagged = sum(1 for text in texts if noisy_spans(text, width, threshold))
    mean_ratio = sum(noise_ratio(text) for text in texts) / len(texts)
    return {"flagged": flagged / len(texts), "mean_ratio": mean_ratio}
