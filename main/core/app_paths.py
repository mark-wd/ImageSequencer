"""Centralized application-owned path resolvers."""

from __future__ import annotations

import os
import sys
from pathlib import Path


APP_DIR_NAME = "ImageSequencer"
CONFIG_FILENAME = "config.json"
ROLLBACK_DIRNAME = "rollback"
AUTOMATIC_SORTING_CACHE_FILENAME = "automatic-sorting-features.sqlite3"


def package_root() -> Path:
    """Return the source package root directory (the ``main`` folder)."""
    return Path(__file__).resolve().parent.parent


def face_models_dir() -> Path:
    """Return the folder of bundled face detection and recognition models."""
    return package_root() / "face_models"


def app_data_dir() -> Path:
    """Return the user-writable application data directory."""
    return _platform_appdata_base_dir() / APP_DIR_NAME


def config_path() -> Path:
    """Return the primary persisted configuration file path."""
    return app_data_dir() / CONFIG_FILENAME


def legacy_config_path() -> Path:
    """Return the old source-tree-relative configuration path for migration."""
    return package_root() / CONFIG_FILENAME


def rollback_dir() -> Path:
    """Return the user-writable rollback manifest directory path."""
    return app_data_dir() / ROLLBACK_DIRNAME


def automatic_sorting_cache_path() -> Path:
    """Return the local feature-cache database used by Automatic Sorting."""
    return app_data_dir() / AUTOMATIC_SORTING_CACHE_FILENAME


def _platform_appdata_base_dir() -> Path:
    if sys.platform.startswith("win"):
        windows_base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if windows_base:
            return Path(windows_base)
        return Path.home() / "AppData" / "Local"

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"

    xdg_config_home = os.environ.get("XDG_CONFIG_HOME")
    if xdg_config_home:
        return Path(xdg_config_home)

    return Path.home() / ".config"
