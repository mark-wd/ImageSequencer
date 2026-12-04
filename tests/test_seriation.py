from __future__ import annotations

import unittest

from main.core.services.seriation import progression_cost, spectral_order


def _similarities(positions: list[float]) -> list[list[float]]:
    return [[1.0 - abs(left - right) for right in positions] for left in positions]


class SpectralOrderTests(unittest.TestCase):
    def test_shuffled_progression_is_recovered_up_to_direction(self) -> None:
        positions = [0.30, 0.00, 0.45, 0.15, 0.60, 0.05, 0.50, 0.20, 0.40]

        order = spectral_order(_similarities(positions))

        self.assertIsNotNone(order)
        recovered = [positions[index] for index in order]
        self.assertIn(recovered, (sorted(positions), sorted(positions, reverse=True)))

    def test_uniform_similarities_have_no_order(self) -> None:
        self.assertIsNone(spectral_order([[1.0] * 5 for _ in range(5)]))

    def test_progression_cost_prefers_the_true_order(self) -> None:
        positions = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        similarities = _similarities(positions)

        in_order = progression_cost([0, 1, 2, 3, 4, 5], similarities)
        scrambled = progression_cost([3, 0, 5, 1, 4, 2], similarities)

        self.assertLess(in_order, scrambled)


if __name__ == "__main__":
    unittest.main()
