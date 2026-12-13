"""Word error rate over consecutive time windows of a recording."""

from itertools import groupby
from typing import List, NamedTuple, Optional, Sequence, Tuple

from assayer.align import edit_counts
from assayer.textnorm import scoring_tokens
from assayer.units import as_percent, ticks_to_seconds


class WindowScore(NamedTuple):
    """
    Scores of one time window, in field order: label (the window start as a clock
    label), words (reference word count), substitutions, deletions, insertions and
    wer (the error rate in report format, or None when there is no reference word).
    """

    label: str
    words: int
    substitutions: int
    deletions: int
    insertions: int
    wer: Optional[float]


def clock_label(seconds: float) -> str:
    """Format a time in seconds as "H:MM:SS", dropping fractions of a second."""
    whole = int(seconds)
    return f"{whole // 3600}:{whole // 60 % 60:02d}:{whole % 60:02d}"


def wer_by_window(utterances: Sequence[Tuple[int, str, str]], window_s: float = 60.0) -> List[WindowScore]:
    """
    Scores recognizer output per fixed-length window of a recording. Each utterance is (offset, reference, hypothesis), where offset is the utterance start in the recognizer's native time unit; the input does not have to be sorted. Windows are consecutive spans of window_s seconds counted from the recording start, and an utterance belongs to the window that contains its start. Reference and hypothesis texts are normalized the way the package prepares text for scoring and aligned with the package's word aligner. Each window reports its start as a clock label, its reference word count, the total substitutions, deletions and insertions of its utterances, and its word error rate (errors divided by reference words) in the package's report format; a window without any reference word reports None as its rate. Windows without utterances are left out and the result is in time order. Raises ValueError when window_s is not positive.

    Input-Output Arguments
    :param utterances: Sequence[Tuple[int, str, str]]. The (offset, reference text, hypothesis text) of every utterance.
    :param window_s: float, optional. The window length in seconds. Defaults to 60.0.
    :return: List[WindowScore]. One score per non-empty window, earliest first.
    """
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    keyed = sorted(
        ((int(ticks_to_seconds(offset) // window_s), ref, hyp) for offset, ref, hyp in utterances),
        key=lambda item: item[0],
    )
    scores = []
    for index, group in groupby(keyed, key=lambda item: item[0]):
        words = subs = dels = ins = 0
        for _, ref, hyp in group:
            hits, s, d, i = edit_counts(scoring_tokens(ref), scoring_tokens(hyp))
            words += hits + s + d
            subs, dels, ins = subs + s, dels + d, ins + i
        wer = as_percent((subs + dels + ins) / words) if words else None
        scores.append(WindowScore(clock_label(index * window_s), words, subs, dels, ins, wer))
    return scores


def worst_window(scores: Sequence[WindowScore]) -> Optional[WindowScore]:
    """The window with the highest error rate (earliest on ties); None when no window has a rate."""
    rated = [score for score in scores if score.wer is not None]
    return max(rated, key=lambda score: score.wer) if rated else None
