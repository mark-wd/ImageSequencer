"""Describe the subject of each image in a group that shares one scene.

Whole-frame descriptors are dominated by the background. The estimates here isolate what
the images of a group do not share, so a sequence can follow where the subject is, which
colors it wears, and how much skin it shows. Every estimate is optional: when the scene
gives no reliable evidence the corresponding value is None and callers fall back to
whole-frame similarity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

from PIL import Image, ImageChops, ImageFilter


SUBJECT_SAMPLE_SIZE = 32
_PIXEL_COUNT = SUBJECT_SAMPLE_SIZE * SUBJECT_SAMPLE_SIZE
_SAMPLE_BYTES = _PIXEL_COUNT * 3

# Largest per-channel difference at which two pixels still count as the same surface.
CHANGE_THRESHOLD = 26
BACKGROUND_MATCH_THRESHOLD = 30
# A shared background only exists when most of a typical frame matches the group median.
MAX_STATIC_FRAME_CHANGE = 0.40
MIN_MOVING_SHARE = 0.004
MAX_MOVING_SHARE = 0.50
# Pixel scatter, in frame units, beyond which changed pixels are noise instead of one subject.
MAX_MOVING_SCATTER = 0.36

BORDER_THICKNESS = 2
MAX_BACKGROUND_COLORS = 4
MIN_BACKGROUND_COLOR_SHARE = 0.10
MIN_BACKGROUND_COVERAGE = 0.75
MIN_SUBJECT_SHARE = 0.01
MAX_SUBJECT_SHARE = 0.80
# Weight of a subject pixel at the frame edge relative to one at the center.
EDGE_PIXEL_WEIGHT = 0.4

# Broad YCbCr range that contains human skin under ordinary lighting. The per-group model
# then narrows it to the chroma this particular subject actually has.
SKIN_MIN_LUMA = 40
SKIN_CB_RANGE = (77, 127)
SKIN_CR_RANGE = (133, 173)
SKIN_CHROMA_RADIUS = 12.0
MIN_SKIN_CANDIDATE_SHARE = 0.02
# Share of a fixed scene's background that may carry a skin-like chroma before that chroma
# is treated as the room's color instead of the subject's.
MAX_BACKGROUND_SKIN_SHARE = 0.02
# Share of that background that may lie within reach of the fitted skin tone. Above it the
# room would be counted as skin wherever the subject uncovers it.
MAX_CONFUSABLE_BACKGROUND_SHARE = 0.10
_SKIN_BIN_SHIFT = 2
_SKIN_BIN_NEIGHBORS = tuple((cb_step, cr_step) for cb_step in (-1, 0, 1) for cr_step in (-1, 0, 1))

_ACHROMATIC_BINS = 4
_HUE_BINS = 12
SKIN_BIN = 0
PALETTE_BIN_COUNT = 1 + _ACHROMATIC_BINS + (2 * _HUE_BINS)


@dataclass(frozen=True)
class SubjectObservation:
    """What one image shows apart from the scene its group shares."""

    # Center of the subject in 0..1 frame units.
    position: tuple[float, float] | None = None
    # Typical distance of the subject's pixels from that center, in the same units.
    extent: float = 0.0
    # Share of the frame the subject covers; None when only its changing part is known.
    size: float | None = None
    # Distribution of subject pixels over skin, achromatic, and hue bins.
    palette: tuple[float, ...] | None = None
    # Share of subject pixels that match the group's skin tone.
    tone_share: float | None = None


def _threshold_table(threshold: int, *, below: bool) -> list[int]:
    return [255 if (value < threshold) == below else 0 for value in range(256)]


_CHANGED_TABLE = _threshold_table(CHANGE_THRESHOLD, below=False)
_BACKGROUND_TABLE = _threshold_table(BACKGROUND_MATCH_THRESHOLD, below=True)
_BORDER_PIXELS = tuple(
    (row * SUBJECT_SAMPLE_SIZE) + column
    for row in range(SUBJECT_SAMPLE_SIZE)
    for column in range(SUBJECT_SAMPLE_SIZE)
    # The bottom edge is left out because standing and seated subjects usually cross it.
    if row < BORDER_THICKNESS
    or column < BORDER_THICKNESS
    or column >= SUBJECT_SAMPLE_SIZE - BORDER_THICKNESS
)
_CENTER_WEIGHTS = tuple(
    1.0
    - (1.0 - EDGE_PIXEL_WEIGHT)
    * max(
        abs((2.0 * (column + 0.5) / SUBJECT_SAMPLE_SIZE) - 1.0),
        abs((2.0 * (row + 0.5) / SUBJECT_SAMPLE_SIZE) - 1.0),
    )
    for row in range(SUBJECT_SAMPLE_SIZE)
    for column in range(SUBJECT_SAMPLE_SIZE)
)


def _ramp(value: int, start: float, width: float) -> float:
    return max(0.0, min(1.0, (value - start) / width))


def _soft_bin(position: float, count: int, *, circular: bool) -> tuple[int, int, float]:
    """Split a continuous bin position between its two nearest bins."""
    lower = math.floor(position)
    fraction = position - lower
    if circular:
        return lower % count, (lower + 1) % count, fraction
    if lower < 0:
        return 0, 0, 0.0
    if lower >= count - 1:
        return count - 1, count - 1, 0.0
    return lower, lower + 1, fraction


# Soft assignments keep a garment near a bin boundary from flipping bins between images.
_COLORFULNESS_BY_SATURATION = tuple(_ramp(value, 40.0, 50.0) for value in range(256))
_COLORFULNESS_BY_VALUE = tuple(_ramp(value, 25.0, 40.0) for value in range(256))
_LIGHTNESS_BY_VALUE = tuple(_ramp(value, 90.0, 75.0) for value in range(256))
_ACHROMATIC_BIN_BY_VALUE = tuple(
    _soft_bin((value - 32.0) / 64.0, _ACHROMATIC_BINS, circular=False) for value in range(256)
)
_HUE_BIN_BY_VALUE = tuple(
    _soft_bin((value * _HUE_BINS / 256.0) - 0.5, _HUE_BINS, circular=True) for value in range(256)
)


def analyze_group_subjects(
    samples: Sequence[bytes],
    *,
    checkpoint: Callable[[], None] | None = None,
) -> list[SubjectObservation] | None:
    """Return one observation per sample, or None when the samples are unusable.

    *samples* are the SUBJECT_SAMPLE_SIZE square RGB thumbnails of one group's images.
    *checkpoint* is invoked between images and may raise to abort the analysis.
    """
    if len(samples) < 3 or any(len(sample) != _SAMPLE_BYTES for sample in samples):
        return None
    size = (SUBJECT_SAMPLE_SIZE, SUBJECT_SAMPLE_SIZE)
    images = [Image.frombytes("RGB", size, sample) for sample in samples]

    background = Image.frombytes("RGB", size, _median_sample(samples))
    changed_pixels: list[list[int]] = []
    for image in images:
        if checkpoint is not None:
            checkpoint()
        changed_pixels.append(_marked_pixels(_changed_mask(image, background)))
    changed_shares = sorted(len(pixels) / _PIXEL_COUNT for pixels in changed_pixels)
    fixed_viewpoint = changed_shares[(len(changed_shares) - 1) // 2] <= MAX_STATIC_FRAME_CHANGE
    moving_placements = [
        _moving_subject_placement(pixels) if fixed_viewpoint else None for pixels in changed_pixels
    ]

    outlined_subjects = _subjects_against_plain_background(samples, images)
    placements: Sequence[tuple[tuple[float, float], float] | None] = moving_placements
    sizes: list[float | None] = [None] * len(samples)
    scene_chroma: tuple[bytes, Sequence[int]] | None = None
    subject_pixels: Sequence[Sequence[int]] | None = None
    skin_samples: Sequence[Sequence[int]] = changed_pixels
    if outlined_subjects is not None:
        subject_pixels = skin_samples = outlined_subjects
        sizes = [len(pixels) / _PIXEL_COUNT for pixels in outlined_subjects]
        # An outline also takes in whatever else stands in front of the backdrop, so what
        # moves against a fixed viewpoint locates the subject better whenever it is known.
        if any(placement is None for placement in moving_placements):
            placements = [_pixel_placement(pixels) for pixels in outlined_subjects]
    elif fixed_viewpoint:
        subject_pixels = _varying_region(changed_pixels)
        if subject_pixels is not None:
            varying = set(subject_pixels[0])
            scene_chroma = (
                background.convert("YCbCr").tobytes(),
                [index for index in range(_PIXEL_COUNT) if index not in varying],
            )

    palettes: list[tuple[float, ...] | None] = [None] * len(samples)
    tone_shares: list[float | None] = [None] * len(samples)
    if subject_pixels is not None:
        chroma = [image.convert("YCbCr").tobytes() for image in images]
        skin_tone = _group_skin_tone(chroma, skin_samples, scene_chroma)
        for index, image in enumerate(images):
            if checkpoint is not None:
                checkpoint()
            palette = _subject_palette(
                image.convert("HSV").tobytes(),
                chroma[index],
                subject_pixels[index],
                skin_tone,
            )
            palettes[index] = palette
            if skin_tone is not None and palette is not None:
                tone_shares[index] = palette[SKIN_BIN]

    return [
        SubjectObservation(
            position=None if placements[index] is None else placements[index][0],
            extent=0.0 if placements[index] is None else placements[index][1],
            size=sizes[index],
            palette=palettes[index],
            tone_share=tone_shares[index],
        )
        for index in range(len(samples))
    ]


def palette_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the overlap of two subject palettes, from 0 (disjoint) to 1 (identical)."""
    return sum(map(min, left, right))


def _median_sample(samples: Sequence[bytes]) -> bytes:
    # With a fixed camera, each pixel shows the background in most frames even though a
    # moving subject covers it in some, so the per-pixel median reconstructs the empty scene.
    middle = (len(samples) - 1) // 2
    return bytes(sorted(values)[middle] for values in zip(*samples))


def _largest_channel_difference(left: Image.Image, right: Image.Image) -> Image.Image:
    red, green, blue = ImageChops.difference(left, right).split()
    return ImageChops.lighter(ImageChops.lighter(red, green), blue)


def _changed_mask(image: Image.Image, background: Image.Image) -> Image.Image:
    mask = _largest_channel_difference(image, background).point(_CHANGED_TABLE)
    return mask.filter(ImageFilter.MedianFilter(3))


def _marked_pixels(mask: Image.Image) -> list[int]:
    return [index for index, value in enumerate(mask.tobytes()) if value]


def _pixel_placement(pixels: Sequence[int]) -> tuple[tuple[float, float], float]:
    """Return the center of *pixels* and their typical distance from it, in frame units."""
    columns = [((index % SUBJECT_SAMPLE_SIZE) + 0.5) / SUBJECT_SAMPLE_SIZE for index in pixels]
    rows = [((index // SUBJECT_SAMPLE_SIZE) + 0.5) / SUBJECT_SAMPLE_SIZE for index in pixels]
    center_x = sum(columns) / len(pixels)
    center_y = sum(rows) / len(pixels)
    variance = sum(
        ((column - center_x) ** 2) + ((row - center_y) ** 2) for column, row in zip(columns, rows)
    ) / len(pixels)
    return (center_x, center_y), math.sqrt(variance)


def _moving_subject_placement(
    pixels: Sequence[int],
) -> tuple[tuple[float, float], float] | None:
    """Locate a subject from the pixels that differ from the group's shared background."""
    share = len(pixels) / _PIXEL_COUNT
    if share < MIN_MOVING_SHARE or share > MAX_MOVING_SHARE:
        return None
    placement = _pixel_placement(pixels)
    if placement[1] > MAX_MOVING_SCATTER:
        return None
    return placement


def _subjects_against_plain_background(
    samples: Sequence[bytes],
    images: Sequence[Image.Image],
) -> list[list[int]] | None:
    """Return every image's subject pixels, or None unless all backgrounds are plain."""
    subjects: list[list[int]] = []
    for sample, image in zip(samples, images):
        pixels = _pixels_unlike_border(sample, image)
        if pixels is None:
            return None
        subjects.append(pixels)
    return subjects


def _varying_region(changed_pixels: Sequence[Sequence[int]]) -> list[list[int]] | None:
    """Return the region that varies across a fixed scene, as every image's subject pixels.

    Against a busy but fixed scene the subject cannot be outlined, but the part of the
    frame that differs between images is where it changes, so each image is described by
    what it shows there.
    """
    occurrences = [0] * _PIXEL_COUNT
    for pixels in changed_pixels:
        for index in pixels:
            occurrences[index] += 1
    required = max(2, math.ceil(len(changed_pixels) * 0.10))
    varying = [index for index, count in enumerate(occurrences) if count >= required]
    if not MIN_SUBJECT_SHARE <= len(varying) / _PIXEL_COUNT <= MAX_SUBJECT_SHARE:
        return None
    return [varying] * len(changed_pixels)


def _pixels_unlike_border(sample: bytes, image: Image.Image) -> list[int] | None:
    """Return the pixels that differ from a plain background sampled at the frame border."""
    cells: dict[tuple[int, int, int], list[int]] = {}
    for index in _BORDER_PIXELS:
        offset = index * 3
        red, green, blue = sample[offset], sample[offset + 1], sample[offset + 2]
        cell = cells.setdefault((red >> 5, green >> 5, blue >> 5), [0, 0, 0, 0])
        cell[0] += 1
        cell[1] += red
        cell[2] += green
        cell[3] += blue

    border_count = len(_BORDER_PIXELS)
    ranked = sorted(cells.items(), key=lambda item: (-item[1][0], item[0]))
    background_colors: list[tuple[int, int, int]] = []
    covered = 0
    for _, (count, red, green, blue) in ranked[:MAX_BACKGROUND_COLORS]:
        if count < MIN_BACKGROUND_COLOR_SHARE * border_count:
            break
        background_colors.append((red // count, green // count, blue // count))
        covered += count
    if covered < MIN_BACKGROUND_COVERAGE * border_count:
        return None

    background_mask: Image.Image | None = None
    for color in background_colors:
        matches = _largest_channel_difference(image, Image.new("RGB", image.size, color)).point(
            _BACKGROUND_TABLE
        )
        background_mask = (
            matches if background_mask is None else ImageChops.lighter(background_mask, matches)
        )
    subject_mask = ImageChops.invert(background_mask).filter(ImageFilter.MedianFilter(3))
    pixels = _marked_pixels(subject_mask)
    if not MIN_SUBJECT_SHARE <= len(pixels) / _PIXEL_COUNT <= MAX_SUBJECT_SHARE:
        return None
    return pixels


def _is_skin_candidate(luma: int, cb: int, cr: int) -> bool:
    return (
        luma >= SKIN_MIN_LUMA
        and SKIN_CB_RANGE[0] <= cb <= SKIN_CB_RANGE[1]
        and SKIN_CR_RANGE[0] <= cr <= SKIN_CR_RANGE[1]
    )


def _group_skin_tone(
    chroma: Sequence[bytes],
    subject_pixels: Sequence[Sequence[int]],
    scene_chroma: tuple[bytes, Sequence[int]] | None = None,
) -> tuple[float, float] | None:
    """Locate the dominant skin-like chroma among the group's subject pixels.

    One subject under one light has a much narrower skin chroma than the generic range, so
    fitting it per group rejects most warm surfaces that are not this subject's skin.

    *scene_chroma* is the YCbCr scene of a fixed viewpoint and its pixels the subject never
    touches. There the subject pixels are not cleanly separated from the room, so skin-like
    chroma the room itself shows is left out, and no tone is returned when the subject's
    skin cannot be told apart from the room.
    """
    room_bins: dict[tuple[int, int], int] = {}
    room_limit = 0.0
    if scene_chroma is not None:
        scene, untouched = scene_chroma
        room_limit = MAX_BACKGROUND_SKIN_SHARE * max(1, len(untouched))
        for index in untouched:
            offset = index * 3
            cb, cr = scene[offset + 1], scene[offset + 2]
            if _is_skin_candidate(scene[offset], cb, cr):
                key = (cb >> _SKIN_BIN_SHIFT, cr >> _SKIN_BIN_SHIFT)
                room_bins[key] = room_bins.get(key, 0) + 1

    def room_presence(center: tuple[int, int]) -> int:
        return sum(
            room_bins.get((center[0] + cb_step, center[1] + cr_step), 0)
            for cb_step, cr_step in _SKIN_BIN_NEIGHBORS
        )

    room_owned = {key for key in room_bins if room_presence(key) >= room_limit}
    bins: dict[tuple[int, int], list[int]] = {}
    subject_total = 0
    candidate_total = 0
    for ycbcr, pixels in zip(chroma, subject_pixels):
        subject_total += len(pixels)
        for index in pixels:
            offset = index * 3
            cb, cr = ycbcr[offset + 1], ycbcr[offset + 2]
            if not _is_skin_candidate(ycbcr[offset], cb, cr):
                continue
            key = (cb >> _SKIN_BIN_SHIFT, cr >> _SKIN_BIN_SHIFT)
            if key in room_owned:
                continue
            candidate_total += 1
            entry = bins.setdefault(key, [0, 0, 0])
            entry[0] += 1
            entry[1] += cb
            entry[2] += cr
    if not bins or candidate_total < MIN_SKIN_CANDIDATE_SHARE * max(1, subject_total):
        return None

    def neighborhood(center: tuple[int, int]) -> list[list[int]]:
        return [
            bins[(center[0] + cb_step, center[1] + cr_step)]
            for cb_step, cr_step in _SKIN_BIN_NEIGHBORS
            if (center[0] + cb_step, center[1] + cr_step) in bins
        ]

    peak = max(bins, key=lambda center: (sum(entry[0] for entry in neighborhood(center)), center))
    around_peak = neighborhood(peak)
    count = sum(entry[0] for entry in around_peak)
    tone = (
        sum(entry[1] for entry in around_peak) / count,
        sum(entry[2] for entry in around_peak) / count,
    )
    if scene_chroma is not None:
        # The palette is read over a region that also shows the room wherever the subject
        # has moved away, so room pixels within reach of the tone would count as skin.
        bin_width = 1 << _SKIN_BIN_SHIFT
        reach = SKIN_CHROMA_RADIUS + bin_width
        confusable = sum(
            count
            for (cb_bin, cr_bin), count in room_bins.items()
            if math.hypot(
                ((cb_bin + 0.5) * bin_width) - tone[0],
                ((cr_bin + 0.5) * bin_width) - tone[1],
            )
            <= reach
        )
        if confusable >= MAX_CONFUSABLE_BACKGROUND_SHARE * max(1, len(scene_chroma[1])):
            return None
    return tone


def _subject_palette(
    hsv: bytes,
    ycbcr: bytes,
    pixels: Sequence[int],
    skin_tone: tuple[float, float] | None,
) -> tuple[float, ...] | None:
    bins = [0.0] * PALETTE_BIN_COUNT
    total = 0.0
    skin_radius_squared = SKIN_CHROMA_RADIUS * SKIN_CHROMA_RADIUS
    for index in pixels:
        offset = index * 3
        weight = _CENTER_WEIGHTS[index]
        total += weight
        if skin_tone is not None:
            cb, cr = ycbcr[offset + 1], ycbcr[offset + 2]
            if (
                _is_skin_candidate(ycbcr[offset], cb, cr)
                and ((cb - skin_tone[0]) ** 2) + ((cr - skin_tone[1]) ** 2) <= skin_radius_squared
            ):
                bins[SKIN_BIN] += weight
                continue

        hue, saturation, value = hsv[offset], hsv[offset + 1], hsv[offset + 2]
        # Hue is meaningless for black, gray, and white, so those go to brightness bins.
        colorful = weight * _COLORFULNESS_BY_SATURATION[saturation] * _COLORFULNESS_BY_VALUE[value]
        neutral = weight - colorful
        if neutral > 0.0:
            lower, upper, fraction = _ACHROMATIC_BIN_BY_VALUE[value]
            bins[1 + lower] += neutral * (1.0 - fraction)
            bins[1 + upper] += neutral * fraction
        if colorful > 0.0:
            lower, upper, fraction = _HUE_BIN_BY_VALUE[hue]
            light = colorful * _LIGHTNESS_BY_VALUE[value]
            dark = colorful - light
            dark_base = 1 + _ACHROMATIC_BINS
            light_base = dark_base + _HUE_BINS
            bins[dark_base + lower] += dark * (1.0 - fraction)
            bins[dark_base + upper] += dark * fraction
            bins[light_base + lower] += light * (1.0 - fraction)
            bins[light_base + upper] += light * fraction
    if total <= 0.0:
        return None
    return tuple(value / total for value in bins)
