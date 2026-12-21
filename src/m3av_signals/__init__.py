"""Frozen implementation of the temporal and terminology caption-quality signals
evaluated in "M3AV: Multi-Source Evaluation of Temporal and Terminology Signals
for Lecture-Caption Accessibility Triage" (ICICIP 2027)."""

from .config import FROZEN
from .text import normalize_text
from .phonetic import phonetic_codes, phonetic_similarity, predict_near_miss
from .temporal import intervals_to_mask, frame_confusion
from .metrics import metric_bundle, wilson_interval, percentile_ci, difference_ci

__all__ = [
    "FROZEN", "normalize_text", "phonetic_codes", "phonetic_similarity",
    "predict_near_miss", "intervals_to_mask", "frame_confusion",
    "metric_bundle", "wilson_interval", "percentile_ci", "difference_ci",
]
