from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from main.core.config_manager import ConfigManager


class ConfigPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.config_path = Path(temp_dir.name) / "config.json"
        self.legacy_path = Path(temp_dir.name) / "legacy.json"
        legacy_patch = patch("main.core.config_manager.legacy_config_path", return_value=self.legacy_path)
        legacy_patch.start()
        self.addCleanup(legacy_patch.stop)

    def assert_no_directory_settings(self) -> None:
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        handling = saved["file_handling"]
        self.assertNotIn("starting_directory", handling)
        self.assertNotIn("source_folders", handling["bulk_dedupe"])
        self.assertNotIn("set_1_folders", handling["set_analysis"])
        self.assertNotIn("set_2_folders", handling["set_analysis"])

    def test_default_and_reset_saves_omit_directory_settings(self) -> None:
        manager = ConfigManager(self.config_path)
        manager.save()
        self.assert_no_directory_settings()
        manager.set("file_handling.starting_directory", "C:/Photos")
        manager.reset_to_defaults()
        self.assert_no_directory_settings()
        self.assertIsNone(manager.get("file_handling.starting_directory"))

    def test_directory_selections_survive_saves_only_in_current_session(self) -> None:
        manager = ConfigManager(self.config_path)
        selections = {
            "file_handling.bulk_dedupe.source_folders": ["C:/Originals", "C:/Copies"],
            "file_handling.set_analysis.set_1_folders": ["C:/Set1"],
            "file_handling.set_analysis.set_2_folders": ["C:/Set2"],
        }
        for key, value in selections.items():
            manager.set(key, value)
        manager.set("file_handling.bulk_dedupe.match_mode", "lenient")
        manager.set("file_handling.set_analysis.recursive_search", False)
        manager.set("custom.preference", "retained")
        self.assert_no_directory_settings()
        reloaded = ConfigManager(self.config_path)
        for key, value in selections.items():
            with self.subTest(key=key):
                self.assertEqual(manager.get(key), value)
                self.assertEqual(reloaded.get(key), [])
        self.assertEqual(reloaded.get("file_handling.bulk_dedupe.match_mode"), "lenient")
        self.assertFalse(reloaded.get("file_handling.set_analysis.recursive_search"))
        self.assertEqual(reloaded.get("custom.preference"), "retained")

    def test_old_directory_settings_are_ignored_and_removed_on_save(self) -> None:
        old_config = {
            "file_handling": {
                "starting_directory": "C:/Old",
                "bulk_dedupe": {"source_folders": ["C:/Old"], "match_mode": "similar"},
                "set_analysis": {"set_1_folders": ["C:/Old1"], "set_2_folders": ["C:/Old2"]},
            },
        }
        for path in (self.legacy_path, self.config_path):
            with self.subTest(path=path):
                path.write_text(json.dumps(old_config), encoding="utf-8")
                manager = ConfigManager(self.config_path)
                handling = manager.get("file_handling")
                self.assertNotIn("starting_directory", handling)
                self.assertEqual(handling["bulk_dedupe"]["source_folders"], [])
                self.assertEqual(handling["set_analysis"]["set_1_folders"], [])
                self.assertEqual(handling["set_analysis"]["set_2_folders"], [])
                self.assertEqual(handling["bulk_dedupe"]["match_mode"], "similar")
                manager.save()
                self.assert_no_directory_settings()


if __name__ == "__main__":
    unittest.main()
