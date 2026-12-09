from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication

from main.ui.main_window import MainWindow


class FolderDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.window = MainWindow()
        self.addCleanup(self._dispose_window)

    def _dispose_window(self) -> None:
        self.window.deleteLater()
        self.app.processEvents()

    def test_load_folder_starts_in_system_downloads_location(self) -> None:
        with tempfile.TemporaryDirectory() as downloads:
            with (
                patch("main.ui.main_window.QStandardPaths.writableLocation", return_value=downloads) as location,
                patch("main.ui.main_window.QFileDialog.getExistingDirectory", return_value="") as picker,
            ):
                self.window.open_folder_dialog()
            location.assert_called_once_with(QStandardPaths.StandardLocation.DownloadLocation)
            self.assertEqual(picker.call_args.args[2], downloads)

    def test_missing_downloads_falls_back_to_home(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            for downloads in ("", str(Path(temp_dir) / "missing")):
                with (
                    self.subTest(downloads=downloads),
                    patch("main.ui.main_window.QStandardPaths.writableLocation", return_value=downloads),
                    patch("main.ui.main_window.QFileDialog.getExistingDirectory", return_value="") as picker,
                ):
                    self.window.open_folder_dialog()
                    self.assertEqual(picker.call_args.args[2], str(Path.home()))


if __name__ == "__main__":
    unittest.main()
