"""Interlinear glossed text (IGT) corpora: example sources, the example reader and the corpus."""

import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from glossbook.validation import check_glossing, gram_labels

Example = Dict[str, object]

_BLOCK_BREAK = re.compile(r"\n[ \t]*\n")


class ExampleSource(ABC):
    """Where glossed examples come from: a text file, a string, rows exported from a database."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used when reporting problems."""

    @abstractmethod
    def blocks(self) -> Iterator[str]:
        """Yield the raw text of every example block, in corpus order."""

    def __iter__(self) -> Iterator[str]:
        return self.blocks()


class TextSource(ExampleSource):
    """Examples stored in one text and separated by blank lines."""

    def __init__(self, text: str, name: str = "<text>") -> None:
        self._text = text
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def blocks(self) -> Iterator[str]:
        for chunk in _BLOCK_BREAK.split(self._text):
            if chunk.strip():
                yield chunk


class ListSource(ExampleSource):
    """Examples that are already split into blocks, e.g. rows of an annotation database export."""

    def __init__(self, blocks: Sequence[str], name: str = "<list>") -> None:
        self._blocks = list(blocks)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def blocks(self) -> Iterator[str]:
        return iter(self._blocks)


def read_example(block: str) -> Example:
    """
    Parses one interlinear glossed example block into aligned morph-gloss pairs. Blank lines and surrounding whitespace are ignored. An optional first line starting with '#' gives the example id (the rest of that line, stripped); after it exactly three lines must follow: the segmented object-language line, the gloss line and the free translation, and any other number of lines raises ValueError. One pair of enclosing single quotes, straight or curly, is removed from the translation. The two word lines are split on whitespace and checked against the corpus glossing conventions before anything is aligned; a convention error, with its rule code and word position, propagates unchanged. Each word and its gloss are then cut at morpheme boundaries (hyphens) and clitic boundaries (equals signs) and paired piece by piece.

    Input-Output Arguments
    :param block: str. The raw text of one example, as yielded by an example source.
    :return: Dict[str, object]. 'id' (str, or None when the block has no id line), 'words' (for each word, the list of its (morph, gloss) tuples) and 'translation' (str).
    """
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    example_id = None
    if lines and lines[0].startswith("#"):
        example_id = lines.pop(0)[1:].strip()
    if len(lines) != 3:
        raise ValueError(f"an example needs a text, a gloss and a translation line, got {len(lines)} lines")
    text_line, gloss_line, translation = lines
    for opening, closing in (("'", "'"), ("‘", "’")):
        if len(translation) >= 2 and translation.startswith(opening) and translation.endswith(closing):
            translation = translation[1:-1]
            break
    words = text_line.split()
    glosses = gloss_line.split()
    check_glossing(words, glosses)
    aligned = []
    for word, gloss in zip(words, glosses):
        aligned.append(list(zip(re.split(r"[-=]", word), re.split(r"[-=]", gloss))))
    return {"id": example_id, "words": aligned, "translation": translation}


class GlossedCorpus:
    """Every example of a source, parsed and checked when the corpus is loaded."""

    def __init__(self, source: ExampleSource) -> None:
        self.name = source.name
        self.examples: List[Example] = [read_example(block) for block in source.blocks()]

    def __len__(self) -> int:
        return len(self.examples)

    def by_id(self, example_id: str) -> Example:
        """The example with the given id; KeyError when there is none."""
        for example in self.examples:
            if example["id"] == example_id:
                return example
        raise KeyError(example_id)

    def gram_tags(self) -> Counter:
        """How often each grammatical label occurs across all glosses of the corpus."""
        counts: Counter = Counter()
        for example in self.examples:
            for word in example["words"]:
                for _, gloss in word:
                    counts.update(gram_labels(gloss))
        return counts

    def morphs_glossed(self, label: str) -> List[Tuple[Optional[str], str]]:
        """(example id, morph) for every morph whose gloss carries the label, in corpus order."""
        hits = []
        for example in self.examples:
            for word in example["words"]:
                for morph, gloss in word:
                    if label in gram_labels(gloss):
                        hits.append((example["id"], morph))
        return hits
