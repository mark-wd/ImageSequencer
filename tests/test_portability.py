from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from main.core.models import ImageItem, RenamePlanEntry
from main.core.path_utils import normalized_path_key, paths_match
from main.core.services.rename_executor import execute_rename_plan
from main.core.services.rename_planner import build_rename_plan, validate_rename_plan


class PathNormalizationTests(unittest.TestCase):
    def test_windows_paths_are_compared_case_insensitively(self) -> None:
        with patch("main.core.path_utils.sys.platform", "win32"):
            left = Path("Shots/Frame_001.JPG")
            right = Path("shots/frame_001.jpg")

            self.assertEqual(normalized_path_key(left), normalized_path_key(right))
            self.assertTrue(paths_match(left, right))

    def test_macos_paths_are_treated_conservatively_case_insensitively(self) -> None:
        with patch("main.core.path_utils.sys.platform", "darwin"):
            left = Path("Shots/Frame_001.JPG")
            right = Path("shots/frame_001.jpg")

            self.assertEqual(normalized_path_key(left), normalized_path_key(right))
            self.assertTrue(paths_match(left, right))

    def test_linux_paths_remain_case_sensitive(self) -> None:
        with patch("main.core.path_utils.sys.platform", "linux"):
            left = Path("Shots/Frame_001.JPG")
            right = Path("shots/frame_001.jpg")

            self.assertNotEqual(normalized_path_key(left), normalized_path_key(right))
            self.assertFalse(paths_match(left, right))


class RenameValidationTests(unittest.TestCase):
    def test_windows_validation_rejects_case_only_target_collisions(self) -> None:
        plan = [
            RenamePlanEntry(Path("folder/A.jpg"), Path("folder/Frame_001.jpg"), 0),
            RenamePlanEntry(Path("folder/B.jpg"), Path("folder/frame_001.jpg"), 1),
        ]

        with patch("main.core.path_utils.sys.platform", "win32"):
            errors = validate_rename_plan(plan)

        self.assertTrue(any("Duplicate target name" in error for error in errors))

    def test_linux_validation_allows_case_distinct_targets(self) -> None:
        plan = [
            RenamePlanEntry(Path("folder/A.jpg"), Path("folder/Frame_001.jpg"), 0),
            RenamePlanEntry(Path("folder/B.jpg"), Path("folder/frame_001.jpg"), 1),
        ]

        with patch("main.core.path_utils.sys.platform", "linux"):
            errors = validate_rename_plan(plan)

        self.assertFalse(any("Duplicate target name" in error for error in errors))

    def test_names_that_escape_the_folder_or_are_invalid_leave_files_untouched(self) -> None:
        cases = [
            ("..\\..\\elsewhere", " "),
            ("Trip/Day1", " "),
            ("Trip", "/"),
            ("D:elsewhere", " "),
            ("CON", "."),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "photo.jpg"
            source.write_bytes(b"a")

            for base_name, separator in cases:
                with self.subTest(base_name=base_name, separator=separator):
                    plan = build_rename_plan(
                        [ImageItem(path=source)],
                        base_name=base_name,
                        separator=separator,
                    )

                    self.assertTrue(validate_rename_plan(plan))
                    result = execute_rename_plan(plan, write_rollback_manifest=False)
                    self.assertFalse(result.success)
                    self.assertEqual([entry.name for entry in Path(temp_dir).iterdir()], ["photo.jpg"])


class RenameExecutionTests(unittest.TestCase):
    def test_execute_rename_plan_still_renames_files_successfully(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source_a = base / "A.jpg"
            source_b = base / "B.jpg"
            source_a.write_bytes(b"a")
            source_b.write_bytes(b"b")

            plan = [
                RenamePlanEntry(source_a, base / "Frame_001.jpg", 0),
                RenamePlanEntry(source_b, base / "Frame_002.jpg", 1),
            ]

            result = execute_rename_plan(plan, write_rollback_manifest=False)

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.renamed_count, 2)
            self.assertFalse(source_a.exists())
            self.assertFalse(source_b.exists())
            self.assertTrue((base / "Frame_001.jpg").exists())
            self.assertTrue((base / "Frame_002.jpg").exists())

    def test_change_of_letter_case_alone_is_still_renamed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source = base / "frame_001.jpg"
            source.write_bytes(b"a")

            result = execute_rename_plan(
                [RenamePlanEntry(source, base / "Frame_001.jpg", 0)],
                write_rollback_manifest=False,
            )

            self.assertTrue(result.success, result.message)
            self.assertEqual(result.renamed_count, 1)
            self.assertEqual([entry.name for entry in base.iterdir()], ["Frame_001.jpg"])


if __name__ == "__main__":
    unittest.main()