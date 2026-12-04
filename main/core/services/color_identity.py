"""Recognize recurring subjects by the distinctive colors they bring into a picture.

A costume or garment keeps its colors whether its wearer fills the frame, stands in a row
of people, or is half out of it, while the area those colors cover changes freely. So a
picture is described by which colors are present, in a few coarse steps of how much, and
two pictures are compared by what they share, each item weighted by how rare it is among
the pictures being compared: a backdrop, skin, or anything else common to all of them
carries no weight. Only the part of the frame a subject normally occupies is read, which
keeps furniture and scenery along the edges out of the description.
"""

from __future__ import annotations

import math
from typing import Sequence

from PIL import Image, ImageChops


IDENTITY_SAMPLE_SIZE = 96
HUE_BINS = 24
# Each hue is split by saturation (muted, vivid) and value (dark, light).
_LEVELS_PER_HUE = 4
_ACHROMATIC_BINS = 4
_CHROMATIC_BINS = HUE_BINS * _LEVELS_PER_HUE
SIGNATURE_BINS = _CHROMATIC_BINS + _ACHROMATIC_BINS
# Channel values are Pillow HSV bytes. Below either floor a pixel has no dependable hue.
_MIN_CHROMATIC_SATURATION = 77
_MIN_CHROMATIC_VALUE = 51
_VIVID_SATURATION = 153
_LIGHT_VALUE = 128
# Shares of the read region at which a color counts as present, clearly present, and
# dominant. A trace of black (a shadow) and a black garment then differ, while a garment
# seen near and far still agrees on the lower steps.
PRESENCE_FLOORS = (0.01, 0.05, 0.20)
# The region read is the frame without these margins; a subject cut off by the frame is
# usually cut at the bottom, so the bottom has none.
_SIDE_MARGIN = 0.20
_TOP_MARGIN = 0.10

_HUE_INDEX = [min(HUE_BINS - 1, raw * HUE_BINS // 256) * _LEVELS_PER_HUE for raw in range(256)]
_SATURATION_LEVEL = [2 if raw >= _VIVID_SATURATION else 0 for raw in range(256)]
_VALUE_LEVEL = [1 if raw >= _LIGHT_VALUE else 0 for raw in range(256)]
_ACHROMATIC_INDEX = [
    _CHROMATIC_BINS + min(_ACHROMATIC_BINS - 1, raw * _ACHROMATIC_BINS // 256)
    for raw in range(256)
]
_HAS_SATURATION = [255 if raw >= _MIN_CHROMATIC_SATURATION else 0 for raw in range(256)]
_HAS_VALUE = [255 if raw >= _MIN_CHROMATIC_VALUE else 0 for raw in range(256)]


def color_signature(image: Image.Image) -> tuple[float, ...]:
    """Return the share of the subject region of *image* covered by each color bin."""
    width, height = image.size
    side = int(width * _SIDE_MARGIN)
    region = image.crop((side, int(height * _TOP_MARGIN), width - side, height))
    hue, saturation, value = region.convert("HSV").split()
    chromatic_index = ImageChops.add(
        hue.point(_HUE_INDEX),
        ImageChops.add(saturation.point(_SATURATION_LEVEL), value.point(_VALUE_LEVEL)),
    )
    is_chromatic = ImageChops.multiply(saturation.point(_HAS_SATURATION), value.point(_HAS_VALUE))
    index = Image.composite(chromatic_index, value.point(_ACHROMATIC_INDEX), is_chromatic)
    counts = index.histogram()[:SIGNATURE_BINS]
    total = max(1, sum(counts))
    return tuple(count / total for count in counts)


class ColorIdentityScores:
    """Pairwise color-identity similarity among one set of pictures."""

    def __init__(self, signatures: Sequence[Sequence[float]]) -> None:
        presences = [_presence(signature) for signature in signatures]
        count = len(presences)
        self._weighted: list[list[float]] = []
        self._present: list[list[tuple[int, float]]] = []
        self._totals: list[float] = []
        if not count:
            return
        # Rarity is squared so that the many half-common colors of a shared setting (skin,
        # hair, furniture) cannot outvote the few rare ones that mark a garment.
        weights = []
        for bin_index in range(len(presences[0])):
            frequency = sum(presence[bin_index] for presence in presences)
            rarity = math.log(count / frequency) if 0.0 < frequency < count else 0.0
            weights.append(rarity * rarity)
        self._weighted = [
            [weight * value for weight, value in zip(weights, presence)] for presence in presences
        ]
        self._present = [
            [(bin_index, value) for bin_index, value in enumerate(weighted) if value > 0.0]
            for weighted in self._weighted
        ]
        self._totals = [sum(weighted) for weighted in self._weighted]

    def score(self, left_index: int, right_index: int) -> float:
        """Return the rarity-weighted share of colors the two pictures have in common."""
        if len(self._present[right_index]) < len(self._present[left_index]):
            left_index, right_index = right_index, left_index
        other = self._weighted[right_index]
        shared = sum(min(value, other[bin_index]) for bin_index, value in self._present[left_index])
        union = self._totals[left_index] + self._totals[right_index] - shared
        return shared / union if union > 0.0 else 0.0

    def tone(self, left_index: int, right_index: int) -> float:
        return 0.0


def _presence(signature: Sequence[float]) -> list[float]:
    """Return how fully each color reaches each presence floor, tolerant of small hue shifts."""
    shares = list(signature)
    for level in range(_LEVELS_PER_HUE):
        ring = [signature[(hue * _LEVELS_PER_HUE) + level] for hue in range(HUE_BINS)]
        for hue in range(HUE_BINS):
            shares[(hue * _LEVELS_PER_HUE) + level] = (
                (0.25 * ring[hue - 1]) + (0.5 * ring[hue]) + (0.25 * ring[(hue + 1) % HUE_BINS])
            )
    return [min(1.0, share / floor) for floor in PRESENCE_FLOORS for share in shares]
