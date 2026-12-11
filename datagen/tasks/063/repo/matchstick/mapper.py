"""Map messy spreadsheet headers onto the fields of a target schema."""

import re
from typing import Dict, Iterable, List, Tuple

from matchstick.metrics import abbreviation_score, edit_distance

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

Assignment = Tuple[str, str, float]


class SchemaMapper:
    """Assigns incoming column headers to schema fields, one header per field."""

    def __init__(self, fields: Iterable[str], min_score: float = 0.6) -> None:
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must lie between 0 and 1")
        self._fields: List[str] = []
        self._min_score = min_score
        for field in fields:
            self.add_field(field)

    def _clean(self, header: str) -> str:
        """Lower-case a header, turn each run of non-alphanumerics into one underscore, trim underscores."""
        return _NON_ALNUM.sub("_", header.lower()).strip("_")

    def add_field(self, field: str) -> None:
        """Append a schema field; its name is cleaned like a header and must be new."""
        name = self._clean(field)
        if not name:
            raise ValueError(f"field name {field!r} is empty after cleaning")
        if name in self._fields:
            raise ValueError(f"duplicate field {name!r}")
        self._fields.append(name)

    def assign(self, headers: List[str]) -> List[Assignment]:
        """
        Assigns incoming spreadsheet headers to schema fields, at most one header per field and one field per header. Each header is cleaned the same way the mapper cleans field names and is then scored against every schema field with the project's abbreviation-aware similarity. Pairs scoring below the mapper's threshold are dropped. The remaining pairs are accepted greedily from the highest score down: equal scores go first to the header that comes earlier in the input and then to the field declared earlier in the schema, and a pair whose header or field is already taken is skipped. Headers that receive no field are left out of the result. Raises ValueError if the same header appears more than once.

        Input-Output Arguments
        :param self: SchemaMapper. The mapper that holds the schema fields, in declaration order, and the minimum accepted score.
        :param headers: List[str]. The raw column headers, in the order they appear in the file.
        :return: List[Tuple[str, str, float]]. One (raw header, field, score) triple per assigned header, in the order of the incoming headers.
        """
        if len(set(headers)) != len(headers):
            raise ValueError("headers must be unique")
        pairs = []
        for h_pos, header in enumerate(headers):
            cleaned = self._clean(header)
            for f_pos, field in enumerate(self._fields):
                score = abbreviation_score(cleaned, field)
                if score >= self._min_score:
                    pairs.append((score, h_pos, f_pos))
        pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
        chosen = {}
        taken_fields = set()
        for score, h_pos, f_pos in pairs:
            if h_pos in chosen or f_pos in taken_fields:
                continue
            chosen[h_pos] = (headers[h_pos], self._fields[f_pos], score)
            taken_fields.add(f_pos)
        return [chosen[pos] for pos in sorted(chosen)]

    def unmatched_fields(self, assignments: List[Assignment]) -> List[str]:
        """Schema fields that received no header, in schema order."""
        used = {field for _, field, _ in assignments}
        return [field for field in self._fields if field not in used]

    def closest_field(self, header: str) -> str:
        """The field with the smallest plain edit distance to a header, for error messages."""
        cleaned = self._clean(header)
        return min(self._fields, key=lambda field: (edit_distance(cleaned, field), field))

    def rename_row(self, row: Dict[str, str], assignments: List[Assignment]) -> Dict[str, str]:
        """Re-key a parsed row from raw headers to schema fields, dropping unassigned columns."""
        return {field: row[header] for header, field, _ in assignments if header in row}
