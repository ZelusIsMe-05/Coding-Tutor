"""Project-wide settings for gramjar."""

from typing import Tuple

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"

DEFAULT_ORDER = 3

# Count at or below which an n-gram is pruned from snapshots, for orders 1, 2, 3.
# Higher orders reuse the last threshold (the same convention as KenLM's --prune).
PRUNE_THRESHOLDS: Tuple[int, ...] = (0, 1, 2)
