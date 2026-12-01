"""Top-level launcher used for local runs and frozen builds."""

from __future__ import annotations

from datetime import datetime
import multiprocessing
from pathlib import Path
import sys
import traceback

from main.core.app_paths import app_data_dir
from main.main import main


STARTUP_ERROR_LOG_FILENAME = "startup-error.log"


def _startup_error_log_path() -> Path:
    return app_data_dir() / STARTUP_ERROR_LOG_FILENAME


def _write_startup_error_log(exc: BaseException) -> Path | None:
    try:
        log_path = _startup_error_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write("=" * 78 + "\n")
            handle.write(f"Timestamp: {datetime.now().isoformat()}\n")
            handle.write(f"Python: {sys.version}\n")
            handle.write(f"Executable: {sys.executable}\n")
            handle.write(f"Platform: {sys.platform}\n")
            handle.write("\n")
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=handle)
            handle.write("\n")
        return log_path
    except Exception:
        return None


def _show_startup_error_dialog(message: str) -> None:
    if sys.platform.startswith("win"):
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None,
                message,
                "Image Sequencer - Startup Error",
                0x10,
            )
            return
        except Exception:
            pass

    print(message, file=sys.stderr)


def run() -> int:
    try:
        return int(main())
    except Exception as exc:
        log_path = _write_startup_error_log(exc)
        message = "Image Sequencer could not start."
        if log_path is not None:
            message += f"\n\nA startup error log was written to:\n{log_path}"
        else:
            message += "\n\nThe error log could not be written."
        # Packaged builds ship without the source launchers, so only the log is offered there.
        if not getattr(sys, "frozen", False):
            if sys.platform.startswith("win"):
                message += (
                    "\n\nYou can also launch ImageSequencer.bat to troubleshoot with a visible console."
                )
            else:
                message += (
                    "\n\nYou can also launch the app from a terminal with: python image_sequencer.py"
                )
        _show_startup_error_dialog(message)
        return 1


if __name__ == "__main__":
    # Frozen Windows builds re-launch this executable for process-pool workers; this hands
    # those launches to multiprocessing instead of starting another app window.
    multiprocessing.freeze_support()
    raise SystemExit(run())
