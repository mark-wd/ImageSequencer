"""Arrange items along one progression using all of their pairwise similarities."""

from __future__ import annotations

import math
from operator import mul
from typing import Sequence


# The factorization below costs O(n^3) pure-Python operations.
SPECTRAL_MAX_ITEMS = 400
_MAX_ITERATIONS = 200
_CONVERGENCE_TOLERANCE = 1e-10
_GOLDEN_RATIO_FRACTION = 0.6180339887498949


def spectral_order(similarities: Sequence[Sequence[float]]) -> list[int] | None:
    """Return item positions sorted along the Fiedler vector of the similarity graph.

    A nearest-neighbor path only looks at adjacent items; this ordering places every item
    so that similar items are close and dissimilar items are far apart, which recovers a
    single sweep through a gradual progression. The direction of the sweep is arbitrary.
    Returns None when the similarities describe no usable progression.
    """
    count = len(similarities)
    if count < 3 or count > SPECTRAL_MAX_ITEMS:
        return None

    off_diagonal = [similarities[row][column] for row in range(count) for column in range(row)]
    low = min(off_diagonal)
    span = max(off_diagonal) - low
    if span <= 1e-9:
        return None
    # Members of one group all score highly, so the ordering signal lives in the group's
    # own similarity range.
    weights = [
        [
            0.0 if row == column else (similarities[row][column] - low) / span
            for column in range(count)
        ]
        for row in range(count)
    ]
    degrees = [sum(row) for row in weights]
    # Adding a constant to every Laplacian entry lifts its zero eigenvalue (the constant
    # vector) above the rest of the spectrum. The matrix becomes positive definite and its
    # smallest eigenvector is the Fiedler vector, which inverse iteration finds quickly.
    shift = 2.0 * max(degrees) / count
    lower = _cholesky_of_shifted_laplacian(weights, degrees, shift)
    if lower is None:
        return None
    columns = [[lower[row][column] for row in range(column, count)] for column in range(count)]

    vector = [((index + 1) * _GOLDEN_RATIO_FRACTION) % 1.0 - 0.5 for index in range(count)]
    for _ in range(_MAX_ITERATIONS):
        solution = _solve(lower, columns, vector)
        mean = sum(solution) / count
        solution = [value - mean for value in solution]
        norm = math.sqrt(sum(map(mul, solution, solution)))
        if norm <= 0.0 or not math.isfinite(norm):
            return None
        if sum(map(mul, solution, vector)) < 0.0:
            norm = -norm
        solution = [value / norm for value in solution]
        change = max(map(abs, map(float.__sub__, solution, vector)))
        vector = solution
        if change < _CONVERGENCE_TOLERANCE:
            break
    return sorted(range(count), key=lambda position: (vector[position], position))


def progression_cost(path: Sequence[int], similarities: Sequence[Sequence[float]]) -> float:
    """Score how badly *path* scatters similar items; lower is a cleaner single sweep.

    Every pair contributes its similarity times its squared distance in the path, so the
    cost compares whole arrangements instead of only their adjacent items.
    """
    cost = 0.0
    for left_rank, left in enumerate(path):
        row = similarities[left]
        for right_rank in range(left_rank + 1, len(path)):
            gap = right_rank - left_rank
            cost += row[path[right_rank]] * gap * gap
    return cost


def _cholesky_of_shifted_laplacian(
    weights: Sequence[Sequence[float]],
    degrees: Sequence[float],
    shift: float,
) -> list[list[float]] | None:
    lower: list[list[float]] = []
    for row_index, weight_row in enumerate(weights):
        row: list[float] = []
        for column_index in range(row_index):
            other = lower[column_index]
            value = (shift - weight_row[column_index]) - sum(map(mul, row, other))
            row.append(value / other[column_index])
        diagonal = degrees[row_index] + shift
        pivot = diagonal - sum(map(mul, row, row))
        if pivot <= 1e-12 * diagonal:
            return None
        row.append(math.sqrt(pivot))
        lower.append(row)
    return lower


def _solve(
    lower: Sequence[Sequence[float]],
    columns: Sequence[Sequence[float]],
    right_hand_side: Sequence[float],
) -> list[float]:
    count = len(lower)
    forward: list[float] = []
    for index in range(count):
        row = lower[index]
        forward.append((right_hand_side[index] - sum(map(mul, row, forward))) / row[index])
    solution = [0.0] * count
    for index in range(count - 1, -1, -1):
        column = columns[index]
        tail = sum(map(mul, column[1:], solution[index + 1 :]))
        solution[index] = (forward[index] - tail) / column[0]
    return solution
