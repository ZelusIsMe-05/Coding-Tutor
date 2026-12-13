"""Input validation shared by the training, splitting and reporting entry points.

Every failure raises ReportInputError with a stable ``code``. The CLI and the
experiment dashboards group failures by that code, so codes and messages are
part of the public contract.
"""

from typing import Mapping, Sequence


class ReportInputError(ValueError):
    """Malformed input for training or evaluation; ``code`` names the problem."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def ensure_parallel(gold: Sequence[object], predicted: Sequence[object]) -> None:
    """Check that gold and predicted labels line up one to one.

    Raises ReportInputError with code "LENGTH_MISMATCH" ("<n> gold labels but <m>
    predictions") when the lengths differ, "EMPTY_INPUT" ("nothing to evaluate")
    when both are empty, and "BAD_LABEL" ("<side> label at position <i> is not a
    non-empty string", side being gold or predicted) for the first offending
    label, gold labels checked first.
    """
    if len(gold) != len(predicted):
        raise ReportInputError(
            "LENGTH_MISMATCH", f"{len(gold)} gold labels but {len(predicted)} predictions"
        )
    if not gold:
        raise ReportInputError("EMPTY_INPUT", "nothing to evaluate")
    for side, labels in (("gold", gold), ("predicted", predicted)):
        for position, label in enumerate(labels):
            if not isinstance(label, str) or not label.strip():
                raise ReportInputError(
                    "BAD_LABEL", f"{side} label at position {position} is not a non-empty string"
                )


def ensure_fraction(name: str, value: float) -> None:
    """Check that a split fraction lies strictly between 0 and 1 (code "BAD_FRACTION")."""
    if not 0.0 < value < 1.0:
        raise ReportInputError("BAD_FRACTION", f"{name} must be between 0 and 1, got {value}")


def ensure_vocabulary(vocabulary: Mapping[str, int]) -> None:
    """Check that a feature vocabulary is non-empty with ids 0..n-1 (code "BAD_VOCABULARY")."""
    if not vocabulary:
        raise ReportInputError("BAD_VOCABULARY", "the vocabulary is empty")
    if sorted(vocabulary.values()) != list(range(len(vocabulary))):
        raise ReportInputError("BAD_VOCABULARY", "feature ids must be dense and start at 0")
