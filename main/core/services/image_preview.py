"""Reduced-resolution, orientation-corrected decoding for image analysis."""

from __future__ import annotations

from PIL import Image, ImageOps


# JPEG decoders can downscale by 2, 4, or 8 during decode. Analysis signatures are at most
# 48 px on a side, so this floor keeps several source pixels per output pixel for resampling
# while skipping most of the decode work for camera-sized images.
PREVIEW_DECODE_MIN_SIZE = (256, 256)
EXIF_ORIENTATION_TAG = 0x0112
AXIS_SWAPPING_ORIENTATIONS = frozenset({5, 6, 7, 8})


def open_oriented_preview(
    image: Image.Image,
    min_size: tuple[int, int] = PREVIEW_DECODE_MIN_SIZE,
) -> tuple[Image.Image, tuple[int, int]]:
    """Return an EXIF-oriented preview of *image* and the oriented full-resolution size.

    The preview is decoded at reduced scale when the format supports it (JPEG); other
    formats decode at full size. *image* must be freshly opened and not yet loaded.
    """
    width, height = image.size
    if image.getexif().get(EXIF_ORIENTATION_TAG) in AXIS_SWAPPING_ORIENTATIONS:
        width, height = height, width
    image.draft(None, min_size)
    return ImageOps.exif_transpose(image), (width, height)
