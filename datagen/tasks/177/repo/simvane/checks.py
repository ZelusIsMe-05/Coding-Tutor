"""Validation of probe words typed by users, reported as stable error codes.

The codes appear in exported probe reports and must not change:

    V001  the probe is empty or only whitespace
    V002  the probe contains whitespace (phrases are not looked up)
    V003  the probe is not in the vocabulary (lookups are case-sensitive)
    V004  the probe was already answered earlier in the same run
"""

from typing import Container, Dict, Optional

EMPTY_PROBE = "V001"
PHRASE_PROBE = "V002"
UNKNOWN_PROBE = "V003"
REPEATED_PROBE = "V004"

_MESSAGES: Dict[str, str] = {
    EMPTY_PROBE: "empty probe",
    PHRASE_PROBE: "phrases cannot be looked up",
    UNKNOWN_PROBE: "word not in vocabulary",
    REPEATED_PROBE: "probe already answered",
}


def probe_error(probe: str, vocabulary: Container[str], answered: Container[str] = ()) -> Optional[str]:
    """Return the error code of an unusable probe, or None if it can be looked up.

    Checks run in code order (V001 to V004) and the first failing one wins; `answered`
    holds the probes already answered in this run.
    """
    if not probe.strip():
        return EMPTY_PROBE
    if any(ch.isspace() for ch in probe):
        return PHRASE_PROBE
    if probe not in vocabulary:
        return UNKNOWN_PROBE
    if probe in answered:
        return REPEATED_PROBE
    return None


def describe(code: str) -> str:
    """Human-readable message for a probe error code, e.g. 'V003: word not in vocabulary'."""
    if code not in _MESSAGES:
        raise KeyError(f"unknown probe error code {code!r}")
    return f"{code}: {_MESSAGES[code]}"
