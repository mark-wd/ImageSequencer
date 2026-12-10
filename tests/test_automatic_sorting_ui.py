from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from main.core.models import AutomaticSortingResult, SuggestedImageGroup
from main.ui.dialogs import AutomaticSortingDialog, AutomaticSortingResultsDialog
from main.ui.main_window import MainWindow


class AutomaticSortingSequenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_grouped_paths_append_without_rearranging_existing_sequence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            paths = [root / f"image-{index}.png" for index in range(4)]
            for index, path in enumerate(paths):
                Image.new("RGB", (30, 30), (index * 40, 40, 200)).save(path)

            window = MainWindow()
            for rank, path in enumerate(paths):
                window._discovery_rank[str(path)] = rank
                window.available_list.addItem(window._create_item(path))

            existing = window.available_list.takeItem(0)
            window.sequence_list.addItem(existing)

            moved_count = window._move_available_paths_to_sequence([paths[3], paths[1]])

            sequence_paths = [
                Path(str(window.sequence_list.item(row).data(Qt.ItemDataRole.UserRole)))
                for row in range(window.sequence_list.count())
            ]
            available_paths = [
                Path(str(window.available_list.item(row).data(Qt.ItemDataRole.UserRole)))
                for row in range(window.available_list.count())
            ]
            self.assertEqual(moved_count, 2)
            self.assertEqual(sequence_paths, [paths[0], paths[3], paths[1]])
            self.assertEqual(available_paths, [paths[2]])
            window.deleteLater()
            self.app.processEvents()

    def test_options_dialog_carries_the_content_type(self) -> None:
        dialog = AutomaticSortingDialog(5, "tight", False, "people")
        unknown = AutomaticSortingDialog(5, "tight", False, "no-such-content")

        self.assertEqual(dialog.options().content_type, "people")
        self.assertEqual(dialog.options().grouping_strength, "tight")
        self.assertFalse(dialog.options().use_capture_context)
        self.assertEqual(unknown.options().content_type, "general")
        dialog.deleteLater()
        unknown.deleteLater()
        self.app.processEvents()

    def test_review_can_reorder_whole_suggested_groups(self) -> None:
        first_group = SuggestedImageGroup((Path("a.jpg"), Path("b.jpg")), 0.9)
        second_group = SuggestedImageGroup((Path("c.jpg"), Path("d.jpg")), 0.85)
        result = AutomaticSortingResult((first_group, second_group), (), (), 4)
        dialog = AutomaticSortingResultsDialog(result)

        dialog.group_list.setCurrentRow(0)
        dialog._move_selected_group(1)

        self.assertEqual(
            dialog.ordered_paths(),
            [Path("c.jpg"), Path("d.jpg"), Path("a.jpg"), Path("b.jpg")],
        )
        dialog.deleteLater()
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
