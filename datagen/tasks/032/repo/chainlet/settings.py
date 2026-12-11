"""Project-wide markers and tuning constants for chainlet models."""

from typing import Dict

BOS = "<s>"
EOS = "</s>"

# Highest n-gram order that counters collect by default.
MAX_ORDER = 3

# Linear-interpolation weight of each n-gram order, tuned on held-out text.
MIX_WEIGHTS: Dict[int, float] = {3: 0.7, 2: 0.25, 1: 0.05}
