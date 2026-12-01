"""Image Sequencer - entry point."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from .core.config_manager import config
from .ui.app_identity import application_icon, set_windows_app_id
from .ui.strings import text
from .ui.main_window import MainWindow
from .ui.typography import font_for_role


def main() -> int:
    set_windows_app_id()
    app = QApplication(sys.argv)
    app.setWindowIcon(application_icon())
    app.setFont(font_for_role(app.font(), "app"))
    app.setApplicationName(text("APP_NAME"))
    app.setApplicationVersion(text("APP_VERSION"))

    window = MainWindow()
    if bool(config.get("ui.window.start_maximized", True)):
        window.showMaximized()
    else:
        window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
