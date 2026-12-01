"""Shared typography helpers for consistent, adaptive UI sizing."""

from __future__ import annotations

from typing import Final

from PySide6.QtGui import QFont, QFontMetrics


ROLE_SPECS: Final[dict[str, dict[str, float | bool]]] = {
    "app": {"scale": 1.05, "max_delta": 1.25, "min_point_size": 10.0, "bold": False},
    "menu": {"scale": 1.12, "max_delta": 2.0, "min_point_size": 10.25, "bold": False},
    "section": {"scale": 1.12, "max_delta": 2.0, "min_point_size": 10.25, "bold": True},
    "title": {"scale": 1.42, "max_delta": 5.0, "min_point_size": 11.5, "bold": True},
    "body": {"scale": 1.06, "max_delta": 1.0, "min_point_size": 10.0, "bold": False},
    "detail": {"scale": 1.03, "max_delta": 0.85, "min_point_size": 9.9, "bold": False},
    "placeholder": {"scale": 1.09, "max_delta": 1.35, "min_point_size": 10.4, "bold": False},
    "caption": {"scale": 1.01, "max_delta": 0.85, "min_point_size": 9.9, "bold": True},
    "button": {"scale": 1.05, "max_delta": 1.0, "min_point_size": 10.0, "bold": True},
    "status": {"scale": 1.0, "max_delta": 0.5, "min_point_size": 9.9, "bold": False},
}


def scaled_font(
    base_font: QFont,
    *,
    scale: float,
    max_delta: float,
    min_point_size: float,
    bold: bool = False,
) -> QFont:
    """Return a font scaled from a base font using bounded relative growth."""
    font = QFont(base_font)
    point_size = font.pointSizeF()
    if point_size <= 0:
        pixel_size = font.pixelSize()
        point_size = (pixel_size * 0.75) if pixel_size > 0 else min_point_size

    scaled_size = point_size * scale
    if scale >= 1.0:
        scaled_size = min(scaled_size, point_size + max_delta)
    else:
        scaled_size = max(scaled_size, point_size - max_delta)

    font.setPointSizeF(max(min_point_size, scaled_size))
    font.setBold(bold)
    return font


def font_for_role(base_font: QFont, role: str) -> QFont:
    """Return a semantic UI font derived from the provided base font."""
    spec = ROLE_SPECS.get(role, ROLE_SPECS["body"])
    return scaled_font(
        base_font,
        scale=float(spec["scale"]),
        max_delta=float(spec["max_delta"]),
        min_point_size=float(spec["min_point_size"]),
        bold=bool(spec["bold"]),
    )


def em_width(font: QFont, ems: float) -> int:
    """Return an approximate width in pixels for the given number of ems."""
    metrics = QFontMetrics(font)
    return int(metrics.horizontalAdvance("M") * ems)
