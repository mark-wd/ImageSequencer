"""Shared reduced-size image loading for thumbnails and previews."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QImage, QImageReader, QPixmap


# Decoding leaves one core for the interface, and more than a few decoders mostly contend
# for the same disk.
THUMBNAIL_DECODE_THREADS = max(1, min(4, (os.cpu_count() or 2) - 1))


def read_scaled_image(path: Path, target_size: QSize) -> QImage:
    """Decode *path* to fit inside *target_size*, keeping its aspect ratio.

    The decoder is asked for the reduced size up front, which is far cheaper than decoding
    the full image and scaling afterwards. Returns a null image when the file cannot be
    read. Safe to call from any thread.
    """
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    source_size = reader.size()
    if source_size.isValid() and source_size.width() > 0 and source_size.height() > 0:
        scale = min(
            target_size.width() / source_size.width(),
            target_size.height() / source_size.height(),
        )
        if scale > 0:
            reader.setScaledSize(
                QSize(
                    max(1, int(source_size.width() * scale)),
                    max(1, int(source_size.height() * scale)),
                )
            )

    image = reader.read()
    if not image.isNull() and (
        image.width() > target_size.width() or image.height() > target_size.height()
    ):
        image = image.scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    return image


def read_scaled_pixmap(path: Path, target_size: QSize) -> QPixmap | None:
    """Return ``read_scaled_image`` as a pixmap, or ``None`` when the file cannot be read."""
    image = read_scaled_image(path, target_size)
    return None if image.isNull() else QPixmap.fromImage(image)


class ScaledPixmapCache:
    """Remember scaled previews so rebuilding a view does not decode each file again."""

    def __init__(self) -> None:
        self._pixmaps: dict[tuple[str, int, int], QPixmap | None] = {}

    def pixmap(self, path: Path, target_size: QSize) -> QPixmap | None:
        key = (str(path), target_size.width(), target_size.height())
        if key not in self._pixmaps:
            self._pixmaps[key] = read_scaled_pixmap(path, target_size)
        return self._pixmaps[key]


class ThumbnailLoader(QObject):
    """Decode thumbnails on background threads and hand them to the interface thread.

    ``loaded`` carries the path text, the requested size, and the decoded image, which is
    null when the file could not be read. It is emitted on the thread that owns the loader,
    and only for requests made since the last ``cancel_all``.
    """

    loaded = Signal(str, QSize, QImage)
    _decoded = Signal(int, str, QSize, QImage)

    def __init__(self) -> None:
        super().__init__()
        self._pool = QThreadPool()
        self._pool.setMaxThreadCount(THUMBNAIL_DECODE_THREADS)
        # Results and queued work from before the latest cancel carry an older generation.
        self._generation = 0
        self._pending: set[tuple[str, int, int]] = set()
        self._decoded.connect(self._deliver)

    def request(self, path: Path, size: QSize) -> None:
        """Queue a decode of *path* at *size* unless the same one is already on its way."""
        key = (str(path), size.width(), size.height())
        if key in self._pending:
            return
        self._pending.add(key)
        self._pool.start(_DecodeTask(self, self._generation, path, QSize(size)))

    def cancel_all(self) -> None:
        """Drop queued work and ignore the results of decodes already running."""
        self._generation += 1
        self._pool.clear()
        self._pending.clear()

    def shutdown(self) -> None:
        """Cancel everything and wait for running decodes, for use before the owner goes away."""
        self.cancel_all()
        self._pool.waitForDone()

    def is_current(self, generation: int) -> bool:
        return generation == self._generation

    def _deliver(self, generation: int, path_text: str, size: QSize, image: QImage) -> None:
        if generation != self._generation:
            return
        self._pending.discard((path_text, size.width(), size.height()))
        self.loaded.emit(path_text, size, image)


class _DecodeTask(QRunnable):
    def __init__(self, loader: ThumbnailLoader, generation: int, path: Path, size: QSize) -> None:
        super().__init__()
        self._loader = loader
        self._generation = generation
        self._path = path
        self._size = size

    def run(self) -> None:  # type: ignore[override]
        loader = self._loader
        if not loader.is_current(self._generation):
            return
        try:
            image = read_scaled_image(self._path, self._size)
        except Exception:
            image = QImage()
        try:
            loader._decoded.emit(self._generation, str(self._path), self._size, image)
        except RuntimeError:
            # The loader was destroyed while this decode was running.
            pass
