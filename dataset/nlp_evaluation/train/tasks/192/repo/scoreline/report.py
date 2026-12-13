"""Plain-text rendering of system rankings for evaluation logs."""

from typing import Iterable, List, Tuple


def format_ranking(rows: Iterable[Tuple[str, float]], title: str = "BLEU") -> List[str]:
    """Render (system, score) rows as aligned lines, one per system, with a header line."""
    rows = list(rows)
    width = max([len(title)] + [len(name) for name, _ in rows])
    lines = [f"{'system'.ljust(width)}  {title}"]
    for rank, (name, score) in enumerate(rows, 1):
        lines.append(f"{name.ljust(width)}  {score:6.2f}  (#{rank})")
    return lines


def format_delta(name_a: str, name_b: str, delta: float) -> str:
    """One line stating how far system A is ahead of (or behind) system B."""
    direction = "ahead of" if delta >= 0 else "behind"
    return f"{name_a} is {abs(delta):.2f} points {direction} {name_b}"
