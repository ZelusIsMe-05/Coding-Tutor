"""Named, versioned store of trained classifiers."""

import re
from typing import Dict, Iterable, List

from shelfmark.errors import UnknownModel
from shelfmark.models import MultinomialNB

_SEPARATORS = re.compile(r"[\s_\-]+")


def canonical_name(name: str) -> str:
    """Lower-case a model name and join its words with single hyphens ('Support_Tickets ' -> 'support-tickets')."""
    return _SEPARATORS.sub("-", name.strip().lower()).strip("-")


class ModelRegistry:
    """Keeps every registered version of each model, plus aliases that point at model names."""

    def __init__(self) -> None:
        self._versions: Dict[str, List[MultinomialNB]] = {}
        self._aliases: Dict[str, str] = {}

    def register(self, name: str, model: MultinomialNB, aliases: Iterable[str] = ()) -> int:
        """Store a new version of the named model and return its 1-based version number."""
        key = canonical_name(name)
        if not key:
            raise ValueError("model name is empty")
        if key in self._aliases:
            raise ValueError(f"'{key}' is already used as an alias")
        versions = self._versions.setdefault(key, [])
        versions.append(model)
        for alias in aliases:
            alias_key = canonical_name(alias)
            if alias_key in self._versions:
                raise ValueError(f"alias '{alias_key}' collides with a model name")
            self._aliases[alias_key] = key
        return len(versions)

    def resolve(self, ref: str) -> MultinomialNB:
        """Return the model a reference points to.

        A reference is a model name or alias, optionally followed by '@<version>'. Names are
        compared after canonical_name, so case, spaces and underscores do not matter. Without
        a version the latest one is returned. Raises UnknownModel for an unknown name or version.
        """
        name, has_version, version = ref.partition("@")
        key = canonical_name(name)
        key = self._aliases.get(key, key)
        versions = self._versions.get(key)
        if not versions:
            raise UnknownModel(f"no model is registered as {ref!r}")
        if not has_version:
            return versions[-1]
        if not version.isdigit() or not 1 <= int(version) <= len(versions):
            raise UnknownModel(f"model '{key}' has no version {version!r}")
        return versions[int(version) - 1]

    def names(self) -> List[str]:
        """Canonical names of every registered model, sorted."""
        return sorted(self._versions)

    def version_count(self, name: str) -> int:
        """Number of versions registered under a model name or alias (0 if unknown)."""
        key = canonical_name(name)
        return len(self._versions.get(self._aliases.get(key, key), []))

    def __contains__(self, ref: str) -> bool:
        try:
            self.resolve(ref)
        except UnknownModel:
            return False
        return True

    def __len__(self) -> int:
        return len(self._versions)
