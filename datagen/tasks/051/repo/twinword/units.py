"""Cost units used by the edit distances.

Distances are computed in small integers so that cheap substitutions add up
exactly; user-facing values are always expressed in edits.
"""

UNITS_PER_EDIT = 4


def to_units(edits: float) -> int:
    """Convert a distance in edits to integer cost units (4 units per edit), rounding to the nearest unit."""
    return round(edits * UNITS_PER_EDIT)


def from_units(units: int) -> float:
    """Convert integer cost units back to a distance in edits."""
    return units / UNITS_PER_EDIT


def describe(units: int) -> str:
    """Human-readable distance, e.g. ``1.25 edits``."""
    edits = from_units(units)
    return f"{edits:g} edit" + ("" if edits == 1 else "s")
