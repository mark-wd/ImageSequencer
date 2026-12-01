from __future__ import annotations

import unittest
from pathlib import Path

from main.core.services.base_name_guesser import guess_base_name


class BaseNameGuesserTests(unittest.TestCase):
    def test_guess_cleans_folder_name_with_bracketed_domain(self) -> None:
        guess = guess_base_name(
            Path(r"C:/images/blue shirts [www.shirtplanet.shop]"),
            [Path("IMG_0001.jpg"), Path("IMG_0002.jpg")],
        )

        self.assertEqual(guess, "Blue shirts")

    def test_guess_prefers_shared_image_name_when_folder_is_unhelpful(self) -> None:
        guess = guess_base_name(
            Path(r"C:/images/202403311122"),
            [
                Path("blue_shirt_001.jpg"),
                Path("blue_shirt_002.jpg"),
                Path("blue_shirt_003.jpg"),
            ],
        )

        self.assertEqual(guess, "Blue shirt")

    def test_guess_can_extract_shared_prefix_from_variants(self) -> None:
        guess = guess_base_name(
            Path(r"C:/images/set-01"),
            [
                Path("blue shirts front 001.jpg"),
                Path("blue shirts back 002.jpg"),
                Path("blue shirts detail 003.jpg"),
            ],
        )

        self.assertEqual(guess, "Blue shirts")

    def test_guess_falls_back_when_folder_and_filenames_are_only_noise(self) -> None:
        guess = guess_base_name(
            Path(r"C:/images/[www.shirtplanet.shop] 20240331"),
            [Path("IMG_0001.jpg"), Path("DSC_0002.jpg")],
        )

        self.assertEqual(guess, "Image")

    def test_guess_preserves_non_latin_folder_name(self) -> None:
        guess = guess_base_name(
            Path("C:/images/青いシャツ [www.shirtplanet.shop]"),
            [Path("IMG_0001.jpg"), Path("IMG_0002.jpg")],
        )

        self.assertEqual(guess, "青いシャツ")

    def test_guess_preserves_non_latin_shared_image_prefix(self) -> None:
        guess = guess_base_name(
            Path("C:/images/set-01"),
            [
                Path("синие рубашки 001.jpg"),
                Path("синие рубашки 002.jpg"),
                Path("синие рубашки 003.jpg"),
            ],
        )

        self.assertEqual(guess, "Синие рубашки")


if __name__ == "__main__":
    unittest.main()