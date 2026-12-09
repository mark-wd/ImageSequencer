"""Configuration manager for Image Sequencer."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .app_paths import config_path as default_config_path
from .app_paths import legacy_config_path
from .config_schema import build_config_with_defaults, persistent_config


class ConfigManager:
    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path or default_config_path()
        self._config: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        active_path = self.config_path
        if not active_path.exists():
            active_path = legacy_config_path()

        loaded: Any = None
        if active_path.exists():
            # Unreadable settings must never prevent startup, so defaults take over.
            try:
                with active_path.open("r", encoding="utf-8") as f:
                    loaded = json.load(f)
            except ValueError:
                _set_aside_invalid_file(active_path)
            except OSError:
                pass
        self._config = build_config_with_defaults(
            persistent_config(loaded) if isinstance(loaded, dict) else None
        )

    def save(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        # Written beside the target and swapped in, so an interrupted save cannot leave a
        # truncated settings file behind.
        pending_path = self.config_path.with_name(self.config_path.name + ".tmp")
        with pending_path.open("w", encoding="utf-8") as f:
            json.dump(persistent_config(self._config), f, indent=2, ensure_ascii=False)
        os.replace(pending_path, self.config_path)

    def get(self, key_path: str, default: Any = None) -> Any:
        node: Any = self._config
        for key in key_path.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def set(self, key_path: str, value: Any, auto_save: bool = True) -> None:
        keys = key_path.split(".")
        node = self._config
        for key in keys[:-1]:
            if key not in node or not isinstance(node[key], dict):
                node[key] = {}
            node = node[key]
        node[keys[-1]] = value
        if auto_save:
            self.save()

    def reset_to_defaults(self, auto_save: bool = True) -> None:
        self._config = build_config_with_defaults(None)
        if auto_save:
            self.save()


def _set_aside_invalid_file(path: Path) -> None:
    """Keep an unparseable settings file for inspection instead of overwriting it."""
    try:
        os.replace(path, path.with_name(path.name + ".invalid"))
    except OSError:
        pass


config = ConfigManager()
