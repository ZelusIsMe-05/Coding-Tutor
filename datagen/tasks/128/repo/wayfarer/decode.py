"""Decoders that turn a sequence scorer into tag sequences."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from wayfarer.models import SequenceScorer
from wayfarer.spans import bio_spans

# Hypotheses that score more than this many log units below the best hypothesis at the
# same position are dropped by the beam decoder. Tuned on the development treebank.
PRUNE_MARGIN = 4.5

# Sentences longer than this are decoded greedily by `decode_corpus`.
MAX_BEAM_LENGTH = 120


@dataclass(frozen=True)
class Decoding:
    """A decoded tag sequence, its total log score and how many hypotheses the beam dropped."""

    tags: Tuple[str, ...]
    score: float
    pruned: int = 0

    def __len__(self) -> int:
        return len(self.tags)

    def pairs(self, words: Sequence[str]) -> List[Tuple[str, str]]:
        """Zip the words of the sentence with their decoded tags."""
        if len(words) != len(self.tags):
            raise ValueError("words and tags differ in length")
        return list(zip(words, self.tags))


def path_score(scorer: SequenceScorer, words: Sequence[str], tags: Sequence[str]) -> float:
    """Total log score of one given tag sequence for the words."""
    if len(words) != len(tags):
        raise ValueError("words and tags differ in length")
    total, prev = 0.0, None
    for word, tag in zip(words, tags):
        total += scorer.transition_score(prev, tag) + scorer.emission_score(tag, word)
        prev = tag
    return total


def greedy_decode(scorer: SequenceScorer, words: Sequence[str]) -> Decoding:
    """Pick the best tag at each position given only the tag chosen just before it."""
    chosen: List[str] = []
    prev, total = None, 0.0
    for word in words:
        best_tag, best = None, -math.inf
        for tag in scorer.tagset:
            score = scorer.transition_score(prev, tag) + scorer.emission_score(tag, word)
            if score > best:
                best_tag, best = tag, score
        chosen.append(best_tag)
        total += best
        prev = best_tag
    return Decoding(tags=tuple(chosen), score=total)


def beam_viterbi(scorer: SequenceScorer, words: Sequence[str]) -> Decoding:
    """
    Finds the best tag sequence for a sentence with a beam-pruned Viterbi search over the scorer's log scores. The score of a tag sequence is the sum, over the positions, of the transition score from the previous tag (from the sentence start at the first position) plus the emission score of the word. After all tags of a position have been scored, every hypothesis that lies more than the decoder's pruning margin below the best hypothesis of that position is dropped and can no longer be extended; a hypothesis exactly at the margin survives. Because of this beam, the result can differ from exact Viterbi. Ties between equally good predecessors, or between equally good final tags, go to the tag that comes first in the scorer's tag order. An empty sentence gives an empty decoding with score 0.0 and nothing pruned.

    Input-Output Arguments
    :param scorer: SequenceScorer. Provides the tag order and the transition and emission log scores.
    :param words: Sequence[str]. The words of the sentence.
    :return: Decoding. The best surviving tag sequence, its total log score and the number of (position, tag) hypotheses dropped by the beam, the last position included.
    """
    if not words:
        return Decoding(tags=(), score=0.0, pruned=0)
    tags = scorer.tagset
    survivors = {None: 0.0}  # None stands for the sentence start
    backpointers = []
    pruned = 0
    for word in words:
        column, back = {}, {}
        for tag in tags:
            emission = scorer.emission_score(tag, word)
            best_prev, best = None, -math.inf
            for prev, prev_score in survivors.items():
                score = prev_score + scorer.transition_score(prev, tag) + emission
                if score > best:
                    best_prev, best = prev, score
            column[tag], back[tag] = best, best_prev
        cutoff = max(column.values()) - PRUNE_MARGIN
        survivors = {tag: score for tag, score in column.items() if score >= cutoff}
        pruned += len(column) - len(survivors)
        backpointers.append(back)
    last = max(survivors, key=survivors.__getitem__)
    path = [last]
    for back in reversed(backpointers[1:]):
        path.append(back[path[-1]])
    path.reverse()
    return Decoding(tags=tuple(path), score=survivors[last], pruned=pruned)


class Decoder(ABC):
    """Common interface of the decoders, so that pipelines can swap them."""

    name = "abstract"

    def __init__(self, scorer: SequenceScorer) -> None:
        self.scorer = scorer

    @abstractmethod
    def decode(self, words: Sequence[str]) -> Decoding:
        """Decode the words of one sentence."""

    def decode_all(self, sentences: Iterable[Sequence[str]]) -> List[Decoding]:
        """Decode every sentence in order."""
        return [self.decode(words) for words in sentences]


class GreedyDecoder(Decoder):
    """Left-to-right decoder without lookahead."""

    name = "greedy"

    def decode(self, words: Sequence[str]) -> Decoding:
        return greedy_decode(self.scorer, words)


class BeamDecoder(Decoder):
    """Beam-pruned Viterbi decoder."""

    name = "beam"

    def decode(self, words: Sequence[str]) -> Decoding:
        return beam_viterbi(self.scorer, words)


def decode_corpus(scorer: SequenceScorer, sentences: Iterable[Sequence[str]]) -> List[Decoding]:
    """Beam-decode each sentence, falling back to greedy decoding for very long ones."""
    beam, greedy = BeamDecoder(scorer), GreedyDecoder(scorer)
    return [
        (greedy if len(words) > MAX_BEAM_LENGTH else beam).decode(words)
        for words in sentences
    ]


def entity_spans(words: Sequence[str], decoding: Decoding) -> List[Tuple[str, str]]:
    """(label, text) pairs for the entities of a BIO decoding."""
    return [(label, " ".join(words[start:end])) for label, start, end in bio_spans(decoding.tags)]


def agreement(first: Decoding, second: Decoding) -> float:
    """Share of positions where two decodings of the same sentence pick the same tag."""
    if len(first) != len(second):
        raise ValueError("decodings of different lengths")
    if not first.tags:
        return 1.0
    same = sum(a == b for a, b in zip(first.tags, second.tags))
    return same / len(first.tags)


def search_errors(scorer: SequenceScorer, sentences: Iterable[Sequence[str]]) -> int:
    """Count sentences where greedy decoding scores higher than the beam (a pruning symptom)."""
    errors = 0
    for words in sentences:
        if greedy_decode(scorer, words).score > beam_viterbi(scorer, words).score:
            errors += 1
    return errors
