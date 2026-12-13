"""Viterbi decoding for HMM taggers whose tables hold integer costs."""

from typing import Dict, List, Mapping, Sequence, Tuple

from tracery.costs import cost_to_logprob

BOUNDARY = "#"
UNSEEN_WORD_COST = 1000  # ten bits: what a tag pays for a word it never emitted

# Function words that only ever take one tag, whatever the tables say.
CLOSED_CLASS = {"a": "DET", "an": "DET", "the": "DET", "and": "CONJ", "or": "CONJ",
                "of": "ADP", "in": "ADP", "on": "ADP"}

CostTable = Mapping[str, Mapping[str, int]]


def candidate_tags(word: str, tags: Sequence[str]) -> List[str]:
    """Tags `word` may receive, in `tags` order: a closed-class word keeps only its fixed tag."""
    fixed = CLOSED_CLASS.get(word.lower())
    return [tag for tag in tags if fixed is None or tag == fixed]


def emission_cost(emissions: CostTable, tag: str, word: str) -> int:
    """Cost of `tag` emitting `word`, matched lower-cased.

    An unknown hyphenated word is scored by what follows its first hyphen, recursively
    ("well-fed-dog" -> "fed-dog" -> "dog"); other unknown words cost UNSEEN_WORD_COST.
    """
    key = word.lower()
    table = emissions.get(tag, {})
    if key in table:
        return table[key]
    if "-" in key:
        return emission_cost(emissions, tag, key.split("-", 1)[1])
    return UNSEEN_WORD_COST


def best_tag_sequence(words: Sequence[str], tags: Sequence[str], transitions: CostTable,
                      emissions: CostTable) -> Tuple[List[str], float]:
    """
    Finds the most likely tag for every word with Viterbi decoding over a first-order HMM whose tables hold the project's integer costs (lower is more likely, and costs add up along a path). Each word may only take the tags the tagger allows for it, so closed-class function words keep their fixed tag. A path leaves the sentence boundary, pays one transition cost between consecutive tags and one emission cost per word, looked up the same way as everywhere else in the tagger (a word a tag never produced is not impossible, it gets the tagger's fallback cost), and finally pays the transition from its last tag back to the sentence boundary. Transitions missing from the table are impossible. The cheapest path wins; when two candidates cost the same, the tag listed first in `tags` is kept. An empty sentence gives an empty path with log probability 0.0, and a ValueError is raised when no path can produce the words.

    Input-Output Arguments
    :param words: Sequence[str]. The tokens of one sentence, in their original casing.
    :param tags: Sequence[str]. The tags to consider, in order of preference for ties.
    :param transitions: Mapping[str, Mapping[str, int]]. Transition costs indexed as transitions[previous][next], with the sentence boundary appearing as a previous tag at the start and as a next tag at the end.
    :param emissions: Mapping[str, Mapping[str, int]]. Emission costs indexed as emissions[tag][word], with lower-cased words.
    :return: Tuple[List[str], float]. The best tag for each word, and the natural-log probability of the whole path.
    """
    if not words:
        return [], 0.0
    start = transitions.get(BOUNDARY, {})
    column = {tag: start[tag] + emission_cost(emissions, tag, words[0])
              for tag in candidate_tags(words[0], tags) if tag in start}
    pointers: List[Dict[str, str]] = []
    for word in words[1:]:
        reached: Dict[str, int] = {}
        back: Dict[str, str] = {}
        for tag in candidate_tags(word, tags):
            for prev, cost in column.items():
                step = transitions.get(prev, {}).get(tag)
                if step is not None and (tag not in reached or cost + step < reached[tag]):
                    reached[tag] = cost + step
                    back[tag] = prev
        column = {tag: cost + emission_cost(emissions, tag, word) for tag, cost in reached.items()}
        pointers.append(back)
    finals = {tag: cost + transitions[tag][BOUNDARY] for tag, cost in column.items()
              if BOUNDARY in transitions.get(tag, {})}
    if not finals:
        raise ValueError("no tag sequence can produce these words")
    last = min(finals, key=finals.__getitem__)
    path = [last]
    for back in reversed(pointers):
        path.append(back[path[-1]])
    path.reverse()
    return path, cost_to_logprob(finals[last])


def path_cost(words: Sequence[str], path: Sequence[str], transitions: CostTable,
              emissions: CostTable) -> int:
    """Total cost of one given tag path, boundary transitions included; KeyError if a transition is missing."""
    if len(words) != len(path):
        raise ValueError("words and path differ in length")
    if not path:
        return 0
    total = 0
    previous = BOUNDARY
    for word, tag in zip(words, path):
        total += transitions[previous][tag] + emission_cost(emissions, tag, word)
        previous = tag
    return total + transitions[previous][BOUNDARY]
