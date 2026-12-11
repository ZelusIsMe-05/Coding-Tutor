"""Annotator accounts and how their names are canonicalized."""

from collections import defaultdict
from typing import Dict, Iterable, List


def handle_for(account: str) -> str:
    """Canonical handle for an account name: the part before any '@', lower-cased, dots removed.

    'M.Kovacs@lab.example.org', 'm.kovacs' and 'mkovacs' all map to 'mkovacs'.
    """
    local = account.strip().split("@", 1)[0]
    return local.replace(".", "").lower()


def group_accounts(accounts: Iterable[str]) -> Dict[str, List[str]]:
    """Group raw account names by canonical handle, keeping each spelling once in first-seen order."""
    groups: Dict[str, List[str]] = defaultdict(list)
    for account in accounts:
        spellings = groups[handle_for(account)]
        if account not in spellings:
            spellings.append(account)
    return dict(groups)
