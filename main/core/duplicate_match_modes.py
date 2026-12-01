"""Named confidence presets for duplicate-analysis workflows."""

from __future__ import annotations


DEDUPE_MATCH_MODE_THRESHOLDS: dict[str, float] = {
    "strict": 0.97,
    "lenient": 0.93,
}

ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS: dict[str, float] = {
    **DEDUPE_MATCH_MODE_THRESHOLDS,
    "similar": 0.85,
}
