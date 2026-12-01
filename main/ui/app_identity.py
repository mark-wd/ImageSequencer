"""Application artwork and native desktop identity."""

from __future__ import annotations

import logging
import sys

from PySide6.QtGui import QIcon

from ..core.app_paths import package_root


WINDOWS_APP_ID = "ImageSequencer.Desktop.1"


def set_windows_app_id() -> None:
    """Set the taskbar grouping identity before Qt creates any windows."""
    if not sys.platform.startswith("win"):
        return

    try:
        import ctypes

        setter = ctypes.OleDLL("shell32").SetCurrentProcessExplicitAppUserModelID
        setter.argtypes = [ctypes.c_wchar_p]
        setter.restype = ctypes.HRESULT
        setter(WINDOWS_APP_ID)
    except (AttributeError, OSError):
        logging.getLogger(__name__).warning("Could not set the Windows application identity", exc_info=True)


def application_icon() -> QIcon:
    """Load packaged artwork independently of the working directory."""
    assets = package_root() / "ui" / "assets"
    extension = "ico" if sys.platform.startswith("win") else "png"
    icon = QIcon(str(assets / f"app-icon.{extension}"))
    if extension == "ico":
        icon.addFile(str(assets / "app-icon.png"))
    return icon
