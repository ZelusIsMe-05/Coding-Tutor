"""Reading, label encoding and splitting of labeled text corpora."""

from collections import Counter
from typing import Iterable, Iterator, List, Sequence, Tuple

from gleaner.labels import canonical_label
from gleaner.settings import MIN_LABEL_SUPPORT, TEST_STRIDE

Example = Tuple[str, str]
Encoded = Tuple[str, int]


class CorpusError(Exception):
    """Base class for problems found in a labeled corpus."""


class MalformedLineError(CorpusError):
    """A corpus line could not be split into a label and a text."""

    def __init__(self, line_number: int, line: str) -> None:
        super().__init__(f"line {line_number}: expected 'label<TAB>text', got {line!r}")
        self.line_number = line_number
        self.line = line


class LabelSetError(CorpusError):
    """Too few labels have enough examples to train a classifier.

    Raised with the labels that did have enough examples; they are kept, as a tuple,
    in the `surviving` attribute.
    """

    def __init__(self, surviving: Sequence[str]) -> None:
        names = ", ".join(surviving) or "none"
        super().__init__(f"need at least two well-supported labels, got: {names}")
        self.surviving = tuple(surviving)


class UnknownLabelIdError(CorpusError, IndexError):
    """An encoded label id is outside the label table."""


def read_examples(lines: Iterable[str]) -> Iterator[Example]:
    """Yield (text, raw label) pairs from 'label<TAB>text' lines, skipping blank and '#' lines."""
    for number, line in enumerate(lines, start=1):
        stripped = line.rstrip("\n")
        if not stripped.strip() or stripped.lstrip().startswith("#"):
            continue
        label, sep, text = stripped.partition("\t")
        if not sep or not text.strip():
            raise MalformedLineError(number, stripped)
        yield text.strip(), label


def encode_examples(examples: Iterable[Example]) -> Tuple[List[Encoded], List[str]]:
    """
    Prepares labeled examples for training by replacing each label with an integer id. Labels are first brought to the canonical form used everywhere else in the project, so different spellings of one label are counted together; examples whose label is blank in that form are ignored. Labels with fewer examples than the project's minimum label support are dropped together with their examples. If fewer than two labels are left (including when there is no input at all), the corpus error for unusable label sets is raised, carrying the labels that survived. The remaining labels get ids by decreasing number of examples, ties broken alphabetically, and the encoded examples keep their input order. The input is read only once, so it may be a generator.

    Input-Output Arguments
    :param examples: Iterable[Tuple[str, str]]. (text, raw label) pairs as written by the annotators.
    :return: Tuple[List[Tuple[str, int]], List[str]]. The (text, label id) pairs of the kept examples, and the canonical label names indexed by their id.
    """
    rows = []
    for text, raw_label in examples:
        label = canonical_label(raw_label)
        if label:
            rows.append((text, label))
    counts = Counter(label for _, label in rows)
    kept = [label for label, count in counts.items() if count >= MIN_LABEL_SUPPORT]
    if len(kept) < 2:
        raise LabelSetError(sorted(kept))
    names = sorted(kept, key=lambda label: (-counts[label], label))
    index = {label: label_id for label_id, label in enumerate(names)}
    encoded = [(text, index[label]) for text, label in rows if label in index]
    return encoded, names


def split_encoded(encoded: Sequence[Encoded], stride: int = TEST_STRIDE) -> Tuple[List[Encoded], List[Encoded]]:
    """Deterministic split: every stride-th example (counting from 1) goes to the test side."""
    if stride < 2:
        raise ValueError("stride must be at least 2")
    train: List[Encoded] = []
    test: List[Encoded] = []
    for position, item in enumerate(encoded, start=1):
        (test if position % stride == 0 else train).append(item)
    return train, test


def decode_label(names: Sequence[str], label_id: int) -> str:
    """Map an encoded label id back to its canonical name."""
    if not 0 <= label_id < len(names):
        raise UnknownLabelIdError(f"unknown label id {label_id} (have {len(names)} labels)")
    return names[label_id]


def label_distribution(encoded: Iterable[Encoded], names: Sequence[str]) -> Counter:
    """Count the encoded examples per canonical label name."""
    return Counter(decode_label(names, label_id) for _, label_id in encoded)
