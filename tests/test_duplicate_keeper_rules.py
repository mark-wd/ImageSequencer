from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from main.core.models import DuplicateRuleset
from main.core.services.duplicate_finder import find_duplicate_groups


COMPRESSION_ONLY_RULESET = DuplicateRuleset(
    prefer_numbered_sequence=False,
    prefer_higher_resolution=False,
    prefer_less_lossy_compression=True,
    prefer_larger_file_size=False,
)


def _reference_image() -> Image.Image:
    image = Image.linear_gradient("L").resize((256, 192)).convert("RGB")
    drawing = ImageDraw.Draw(image)
    drawing.rectangle((30, 40, 110, 160), fill=(40, 90, 160))
    drawing.ellipse((130, 50, 230, 150), fill=(220, 180, 60))
    return image


class CompressionKeeperRuleTests(unittest.TestCase):
    """Paths are named so lexical order alone would pick the wrong keeper."""

    def _keeper_for(self, root: Path, files: dict[str, dict]) -> str:
        image = _reference_image()
        paths = []
        for name, save_options in files.items():
            path = root / name
            image.save(path, **save_options)
            paths.append(path)
        result = find_duplicate_groups(paths, ruleset=COMPRESSION_ONLY_RULESET)
        self.assertEqual(len(result.groups), 1)
        return result.groups[0].keeper_path.name

    def test_higher_quality_jpeg_is_kept_over_lower_quality_copy(self) -> None:
        with TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            keeper = self._keeper_for(
                Path(temp_dir),
                {"a_low.jpg": {"quality": 55}, "b_high.jpg": {"quality": 95}},
            )
        self.assertEqual(keeper, "b_high.jpg")

    def test_lossless_png_is_kept_over_high_quality_jpeg(self) -> None:
        with TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            keeper = self._keeper_for(
                Path(temp_dir),
                {"a.jpg": {"quality": 98}, "b.png": {}},
            )
        self.assertEqual(keeper, "b.png")


class NameTieBreakTests(unittest.TestCase):
    def test_original_name_is_kept_over_an_identical_copy(self) -> None:
        with TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            image = _reference_image()
            for name in ("holiday copy.png", "holiday.png", "holiday (2).png"):
                image.save(root / name)

            result = find_duplicate_groups(sorted(root.iterdir()))

        self.assertEqual(len(result.groups), 1)
        self.assertEqual(result.groups[0].keeper_path.name, "holiday.png")


if __name__ == "__main__":
    unittest.main()
