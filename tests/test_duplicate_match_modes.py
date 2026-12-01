from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageEnhance

from main.core.duplicate_match_modes import (
    ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS,
    DEDUPE_MATCH_MODE_THRESHOLDS,
)
from main.core.services.duplicate_finder import find_duplicate_groups


class DuplicateMatchModeTests(unittest.TestCase):
    @staticmethod
    def _build_reference_image() -> Image.Image:
        image = Image.linear_gradient("L").resize((256, 256))
        drawing = ImageDraw.Draw(image)
        drawing.rectangle((35, 40, 120, 190), fill=35)
        drawing.ellipse((125, 55, 235, 175), fill=220)
        return image

    def test_advanced_dedupe_includes_similar_at_eighty_five_percent(self) -> None:
        self.assertEqual(ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS["similar"], 0.85)

    def test_similar_is_broader_than_lenient(self) -> None:
        self.assertLess(
            ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS["similar"],
            ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS["lenient"],
        )

    def test_similar_does_not_change_discovered_dedupe_modes(self) -> None:
        self.assertNotIn("similar", DEDUPE_MATCH_MODE_THRESHOLDS)

    def test_similar_finds_a_slightly_reframed_image_that_lenient_does_not(self) -> None:
        with TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            original_path = root / "original.png"
            reframed_path = root / "reframed.png"

            original = self._build_reference_image()
            reframed = original.crop((19, 19, 237, 237)).resize((256, 256))
            reframed = ImageEnhance.Brightness(reframed).enhance(0.7)
            original.save(original_path)
            reframed.save(reframed_path)

            lenient_result = find_duplicate_groups(
                [original_path, reframed_path],
                confidence_threshold=ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS["lenient"],
            )
            similar_result = find_duplicate_groups(
                [original_path, reframed_path],
                confidence_threshold=ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS["similar"],
            )

            self.assertEqual(lenient_result.groups, [])
            self.assertEqual(len(similar_result.groups), 1)

    def test_similar_widens_the_hash_prefilter_for_framing_changes(self) -> None:
        with TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            original_path = root / "original.png"
            reframed_path = root / "reframed.png"

            original = self._build_reference_image()
            reframed = original.crop((20, 20, 236, 236)).resize((256, 256))
            original.save(original_path)
            reframed.save(reframed_path)

            lenient_result = find_duplicate_groups(
                [original_path, reframed_path],
                confidence_threshold=ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS["lenient"],
            )
            similar_result = find_duplicate_groups(
                [original_path, reframed_path],
                confidence_threshold=ADVANCED_DEDUPE_MATCH_MODE_THRESHOLDS["similar"],
            )

            self.assertEqual(lenient_result.groups, [])
            self.assertEqual(len(similar_result.groups), 1)


if __name__ == "__main__":
    unittest.main()
