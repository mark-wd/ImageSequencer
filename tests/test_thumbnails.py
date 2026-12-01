from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QApplication

from main.ui.thumbnails import ThumbnailLoader


class ThumbnailLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _wait_for(self, condition, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(condition(), "timed out waiting for thumbnail delivery")

    def test_requested_thumbnails_are_delivered_scaled_to_fit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            wide = Path(temp_dir) / "wide.png"
            unreadable = Path(temp_dir) / "unreadable.png"
            Image.new("RGB", (400, 100), (200, 30, 30)).save(wide)
            unreadable.write_bytes(b"not an image")
            loader = ThumbnailLoader()
            delivered: dict[str, tuple[int, int]] = {}
            loader.loaded.connect(
                lambda path_text, _size, image: delivered.__setitem__(
                    path_text, (image.width(), image.height())
                )
            )

            loader.request(wide, QSize(80, 80))
            loader.request(unreadable, QSize(80, 80))
            self._wait_for(lambda: len(delivered) == 2)
            loader.shutdown()

        self.assertEqual(delivered[str(wide)], (80, 20))
        self.assertEqual(delivered[str(unreadable)], (0, 0))

    def test_cancelled_requests_are_not_delivered(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            paths = [Path(temp_dir) / f"image-{index}.png" for index in range(8)]
            for path in paths:
                Image.new("RGB", (64, 64), (10, 10, 10)).save(path)
            loader = ThumbnailLoader()
            delivered: list[str] = []
            loader.loaded.connect(lambda path_text, _size, _image: delivered.append(path_text))

            for path in paths:
                loader.request(path, QSize(32, 32))
            loader.shutdown()
            self.app.processEvents()

        self.assertEqual(delivered, [])


if __name__ == "__main__":
    unittest.main()
