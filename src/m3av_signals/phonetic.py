"""Frozen terminology signal: symmetric Double Metaphone code overlap between a
reference phrase and an ASR hypothesis phrase (Metaphone 0.6)."""

try:
    from metaphone import doublemetaphone
except ImportError:  # Metaphone 0.6 fails to build on recent setuptools; use the bundled copy
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party"))
    from metaphone import doublemetaphone

from .config import FROZEN
from .text import normalize_text


def phonetic_codes(text):
    """One set of Double Metaphone codes (primary and secondary) per token."""
    codes = []
    for token in normalize_text(text).split():
        primary, secondary = doublemetaphone(token)
        token_codes = {c for c in (primary, secondary) if c}
        if token_codes:
            codes.append(token_codes)
    return codes


def phonetic_similarity(reference, hypothesis):
    """Mean of forward and reverse token-match proportions; 0.0 if either side
    has no codes."""
    a_codes = phonetic_codes(reference)
    b_codes = phonetic_codes(hypothesis)
    if not a_codes or not b_codes:
        return 0.0
    forward = sum(any(a & b for b in b_codes) for a in a_codes) / len(a_codes)
    reverse = sum(any(a & b for a in a_codes) for b in b_codes) / len(b_codes)
    return (forward + reverse) / 2


def predict_near_miss(reference, hypothesis, threshold=None):
    threshold = FROZEN["terminology_threshold"] if threshold is None else threshold
    return phonetic_similarity(reference, hypothesis) >= threshold
