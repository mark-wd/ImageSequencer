from __future__ import annotations

import unittest

from PIL import Image, ImageDraw

from main.core.services.color_identity import ColorIdentityScores, color_signature


RED = (200, 40, 50)
BLUE = (40, 70, 190)


def _picture(*patches: tuple[tuple[int, int, int, int], tuple[int, int, int]]) -> tuple[float, ...]:
    image = Image.new("RGB", (96, 96), (16, 16, 18))
    drawing = ImageDraw.Draw(image)
    for box, color in patches:
        drawing.rectangle(box, fill=color)
    return color_signature(image)


class ColorIdentityScoresTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scores = ColorIdentityScores(
            [
                _picture(((24, 14, 70, 80), RED)),  # 0: red subject filling the frame
                _picture(((56, 50, 70, 70), RED)),  # 1: the same red, small and elsewhere
                _picture(((24, 14, 70, 80), BLUE)),  # 2: blue subject
                _picture(((24, 40, 40, 70), RED), ((56, 40, 72, 70), BLUE)),  # 3: both
            ]
        )

    def test_a_shared_color_matches_whatever_area_it_covers(self) -> None:
        self.assertGreater(self.scores.score(0, 1), self.scores.score(0, 2))
        self.assertGreater(self.scores.score(0, 1), self.scores.score(1, 2))

    def test_a_backdrop_common_to_every_picture_does_not_match_them(self) -> None:
        self.assertEqual(self.scores.score(0, 2), 0.0)

    def test_a_picture_of_two_subjects_matches_each_of_them(self) -> None:
        apart = self.scores.score(0, 2)

        self.assertGreater(self.scores.score(3, 0), apart)
        self.assertGreater(self.scores.score(3, 2), apart)

    def test_scores_are_symmetric(self) -> None:
        self.assertEqual(self.scores.score(1, 3), self.scores.score(3, 1))


if __name__ == "__main__":
    unittest.main()
