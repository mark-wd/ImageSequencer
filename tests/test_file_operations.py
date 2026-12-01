from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from main.core.config_manager import ConfigManager
from main.core.config_schema import DEFAULT_CONFIG
from main.core.services import trash_service
from main.core.services.trash_service import move_paths_to_trash


class ConfigLoadingTests(unittest.TestCase):
    def test_unparseable_settings_fall_back_to_defaults_and_are_kept_aside(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text('{"naming": {"start_from": 7', encoding="utf-8")

            manager = ConfigManager(config_path)

            self.assertEqual(
                manager.get("naming.start_from"),
                DEFAULT_CONFIG["naming"]["start_from"],
            )
            manager.set("naming.start_from", 5)
            self.assertEqual(ConfigManager(config_path).get("naming.start_from"), 5)
            self.assertTrue(config_path.with_name("config.json.invalid").exists())


class TrashBatchTests(unittest.TestCase):
    def test_cancelled_batch_reports_the_files_already_trashed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = [Path(temp_dir) / f"file-{index}.jpg" for index in range(3)]
            for path in paths:
                path.write_bytes(b"x")
            trashed: list[str] = []

            with patch.object(
                trash_service,
                "_resolve_send_to_trash",
                return_value=(trashed.append, None),
            ):
                result = move_paths_to_trash(paths, cancel_callback=lambda: len(trashed) >= 1)

            self.assertTrue(result.cancelled)
            self.assertEqual(result.moved_paths, (paths[0],))
            self.assertEqual(trashed, [str(paths[0])])


if __name__ == "__main__":
    unittest.main()
