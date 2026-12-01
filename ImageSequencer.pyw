"""Windows GUI launcher that starts Image Sequencer without a console window."""

from __future__ import annotations

from image_sequencer import run


if __name__ == "__main__":
    raise SystemExit(run())