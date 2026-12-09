from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QUrl
from PySide6.QtWidgets import QApplication

from main.core.services.base_name_guesser import guess_base_name
from main.ui.main_window import MainWindow


class BaseNameGuesserIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory(prefix="image-sequencer-tests-")
        self.addCleanup(self.temp_dir.cleanup)
        self.window = MainWindow()
        self.addCleanup(self._dispose_window)
        self.window.guess_base_name_btn.setChecked(True)

    def _dispose_window(self) -> None:
        self.window.deleteLater()
        self.app.processEvents()

    def _make_folder(self, name: str, image_prefix: str) -> Path:
        folder = Path(self.temp_dir.name) / name
        folder.mkdir()
        for index in range(2):
            Image.new("RGB", (10, 10)).save(folder / f"{image_prefix}_{index:03}.png")
        return folder

    def _drop_folder(self, folder: Path) -> None:
        mime_data = QMimeData()
        mime_data.setUrls([QUrl.fromLocalFile(str(folder))])
        previous_name = self.window.base_name_input.text()
        with patch.object(self.window, "_start_worker") as start_worker:
            self.assertTrue(self.window._handle_folder_drop_from_mime_data(mime_data))
        self.assertEqual(self.window.base_name_input.text(), previous_name)
        worker = start_worker.call_args.args[0]
        result = worker._execute()
        with patch.object(self.window, "_apply_item_visual"):
            start_worker.call_args.kwargs["finished_handler"](result)
        worker.deleteLater()

    def test_new_folder_drop_refreshes_guess_after_manual_edit(self) -> None:
        first = self._make_folder("202403311122", "blue_shirts")
        second = self._make_folder("202403311123", "red_shirts")
        self._drop_folder(first)
        self.assertEqual(
            self.window.base_name_input.text(), guess_base_name(first, sorted(first.glob("*.png")))
        )
        self.window.base_name_input.setText("Manually edited name")

        self._drop_folder(second)

        self.assertEqual(
            self.window.base_name_input.text(), guess_base_name(second, sorted(second.glob("*.png")))
        )

    def test_new_folder_drop_preserves_name_when_guessing_disabled(self) -> None:
        first = self._make_folder("202403311122", "blue_shirts")
        second = self._make_folder("202403311123", "red_shirts")
        self._drop_folder(first)
        self.window.guess_base_name_btn.setChecked(False)
        previous_name = self.window.base_name_input.text()

        self._drop_folder(second)

        self.assertEqual(self.window.base_name_input.text(), previous_name)

    def test_same_folder_reload_preserves_manual_edit(self) -> None:
        folder = self._make_folder("202403311122", "blue_shirts")
        self._drop_folder(folder)
        manual_name = "Manually edited name"
        self.window.base_name_input.setText(manual_name)

        self._drop_folder(folder)

        self.assertEqual(self.window.base_name_input.text(), manual_name)


if __name__ == "__main__":
    unittest.main()
