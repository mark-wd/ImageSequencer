"""Central configuration schema/defaults for Image Sequencer."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "ui": {
        "window": {
            "width": 1280,
            "height": 860,
            "start_maximized": True,
        },
        "file_lists": {
            "thumbnail_size": "small",
            "show_video_files": False,
        },
    },
    "file_handling": {
        "supported_formats": [
            "jpg",
            "jpeg",
            "jpe",
            "jfif",
            "png",
            "webp",
            "bmp",
            "gif",
            "tif",
            "tiff",
        ],
        "supported_video_formats": [
            "mp4",
            "mov",
            "mkv",
            "avi",
            "webm",
            "m4v",
            "wmv",
            "mpg",
            "mpeg",
        ],
        "recursive_search": True,
        "max_file_count": 2000,
        "rollback_manifest_enabled": False,
        "automatic_sorting": {
            "grouping_strength": "balanced",
            "use_capture_context": True,
            "content_type": "general",
        },
        "dedupe": {
            "enabled": True,
            "include_near_duplicates": True,
            "match_mode": "strict",
            "confidence_threshold": 0.97,
            "max_pairwise_checks": 200000,
        },
        "bulk_dedupe": {
            "source_folders": [],
            "recursive_search": True,
            "include_near_duplicates": True,
            "match_mode": "strict",
            "max_total_files": 250000,
            "max_pairwise_checks": 5000000,
            "prefer_numbered_sequence": True,
            "prefer_higher_resolution": True,
            "prefer_less_lossy_compression": True,
            "prefer_larger_file_size": True,
        },
        "set_analysis": {
            "set_1_folders": [],
            "set_2_folders": [],
            "recursive_search": True,
            "include_near_duplicates": True,
            "match_mode": "strict",
            "max_total_files": 250000,
            "max_pairwise_checks": 5000000,
            "prefer_numbered_sequence": True,
            "prefer_higher_resolution": True,
            "prefer_less_lossy_compression": True,
            "prefer_larger_file_size": True,
            "open_after_consolidation": True,
        },
    },
    "naming": {
        "default_base_name": "Image",
        "guess_base_name": False,
        "start_from": 1,
        "increment": 1,
        "leading_zeros": 3,
        "separator": " ",
    },
}

LEGACY_BULK_DEDUPE_DEFAULTS: dict[str, Any] = {
    "max_total_files": 50000,
    "max_pairwise_checks": 500000,
}


def persistent_config(config: dict[str, Any]) -> dict[str, Any]:
    """Copy settings without session-only folders or the retired starting directory."""
    result = deepcopy(config)
    for key_path in (
        "file_handling.starting_directory",
        "file_handling.bulk_dedupe.source_folders",
        "file_handling.set_analysis.set_1_folders",
        "file_handling.set_analysis.set_2_folders",
    ):
        keys = key_path.split(".")
        node = result
        for key in keys[:-1]:
            node = node.get(key)
            if not isinstance(node, dict):
                break
        else:
            node.pop(keys[-1], None)
    return result


def build_config_with_defaults(user_config: dict[str, Any] | None) -> dict[str, Any]:
    """Return a merged config where schema defaults are always present."""
    merged = deepcopy(DEFAULT_CONFIG)
    if isinstance(user_config, dict):
        _deep_merge(merged, user_config)
        _apply_compatibility_migrations(merged, user_config)
    return merged


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> None:
    for key, value in override.items():
        current = base.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            _deep_merge(current, value)
        else:
            base[key] = value


def _apply_compatibility_migrations(
    merged: dict[str, Any],
    original_user_config: dict[str, Any],
) -> None:
    """Apply targeted migrations for older persisted config values.

    Preserve explicit user customizations, but upgrade values that still match
    legacy defaults from earlier builds.
    """
    ui = merged.get("ui")
    if isinstance(ui, dict):
        file_lists = ui.get("file_lists")
        if isinstance(file_lists, dict):
            file_lists.pop("display_mode", None)

    file_handling = original_user_config.get("file_handling")
    if not isinstance(file_handling, dict):
        return

    bulk_dedupe = file_handling.get("bulk_dedupe")
    if not isinstance(bulk_dedupe, dict):
        return

    merged_bulk = merged.get("file_handling", {}).get("bulk_dedupe")
    if not isinstance(merged_bulk, dict):
        return

    for key, legacy_value in LEGACY_BULK_DEDUPE_DEFAULTS.items():
        if bulk_dedupe.get(key) == legacy_value:
            merged_bulk[key] = DEFAULT_CONFIG["file_handling"]["bulk_dedupe"][key]
