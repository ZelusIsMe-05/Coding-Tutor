"""Speech pacing: place the words of an utterance on the vocoder's frame timeline."""

from typing import Iterable, List, NamedTuple, Sequence

from syllabix.counting import count_syllables

FRAME_PERIOD_MS = 5.0  # analysis frame shift of the vocoder


class WordTiming(NamedTuple):
    """Where one spoken word sits in the utterance: word, start_ms, end_ms and syllables."""

    word: str
    start_ms: int
    end_ms: int
    syllables: int


def frames_to_ms(frames: int) -> int:
    """Convert a number of vocoder frames (5 ms each) to whole milliseconds."""
    return int(round(frames * FRAME_PERIOD_MS))


def ms_to_frames(ms: float) -> int:
    """Convert milliseconds to the nearest whole number of vocoder frames."""
    return int(round(ms / FRAME_PERIOD_MS))


def schedule_words(words: Iterable[str], frames_per_syllable: int = 40, gap_frames: int = 10) -> List[WordTiming]:
    """
    Lays the words of an utterance out one after another on the speech timeline. Each word lasts frames_per_syllable vocoder frames for every syllable it has, and a gap of gap_frames frames separates it from the next spoken word (there is no gap before the first word). Tokens that have no syllables, such as punctuation, are skipped and add no gap. Start and end times are reported in milliseconds from the start of the utterance. A frames_per_syllable that is not positive or a negative gap_frames raises ValueError.

    Input-Output Arguments
    :param words: Iterable[str]. The tokens of the utterance, in speaking order.
    :param frames_per_syllable: int, optional. Vocoder frames spent on each syllable. Defaults to 40.
    :param gap_frames: int, optional. Vocoder frames of silence between two consecutive spoken words. Defaults to 10.
    :return: List[WordTiming]. One timing per spoken word, in order, with the original token, its start and end time in milliseconds and its syllable count.
    """
    if frames_per_syllable <= 0 or gap_frames < 0:
        raise ValueError("frames_per_syllable must be positive and gap_frames non-negative")
    timings: List[WordTiming] = []
    cursor = 0
    for word in words:
        syllables = count_syllables(word)
        if syllables == 0:
            continue
        end = cursor + syllables * frames_per_syllable
        timings.append(WordTiming(word, frames_to_ms(cursor), frames_to_ms(end), syllables))
        cursor = end + gap_frames
    return timings


def utterance_ms(timings: Sequence[WordTiming]) -> int:
    """Length of the utterance in milliseconds: the end of its last word, or 0."""
    return timings[-1].end_ms if timings else 0


def syllables_per_second(timings: Sequence[WordTiming]) -> float:
    """Average speaking rate over the whole utterance, pauses included."""
    total_ms = utterance_ms(timings)
    if total_ms == 0:
        return 0.0
    return sum(t.syllables for t in timings) * 1000 / total_ms
