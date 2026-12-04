"""Tell which recurring people appear in each picture from descriptions of their faces."""

from __future__ import annotations

from array import array
import heapq
from operator import add
from typing import Callable, Sequence

from .face_identity import SAME_PERSON_SIMILARITY, FaceDescription, face_similarity


# Fewest pictures a face has to recur in before it counts as one of the people of a shoot.
MIN_PERSON_FACES = 3
# Unclear faces resemble each other a little whoever they belong to, which now and then
# gathers a few faces of different people. A cluster of fewer faces than this is therefore
# only taken for a person when its faces match this well on average.
MIN_UNQUESTIONED_PERSON_FACES = 6
MIN_PERSON_COHESION = 0.5
# A face this much smaller than the largest in its picture belongs to the background.
MIN_RELATIVE_FACE_SIZE = 0.4
# Recognition compares every pair of faces, so a very large set is cut to its largest faces.
MAX_COMPARED_FACES = 2000
# Share of the people of two pictures that must be the same for the pictures to belong together.
SAME_CAST_SIMILARITY = 0.7


def recognize_people(
    faces_by_picture: Sequence[Sequence[FaceDescription]],
    checkpoint: Callable[[], None] | None = None,
) -> list[frozenset[int]]:
    """Return the people recognized in each picture, numbered alike across the pictures.

    A person is a face that recurs across pictures. Two faces in one picture are never the
    same person, and faces that recur too little, or a little and vaguely, are left out.
    """
    faces = [
        (picture, face)
        for picture, described in enumerate(faces_by_picture)
        for face in _foreground_faces(described)
    ]
    if len(faces) > MAX_COMPARED_FACES:
        largest = sorted(range(len(faces)), key=lambda number: (-faces[number][1].size, number))
        faces = [faces[number] for number in sorted(largest[:MAX_COMPARED_FACES])]

    def in_different_pictures(left: Sequence[int], right: Sequence[int]) -> bool:
        return {faces[member][0] for member in left}.isdisjoint(
            faces[member][0] for member in right
        )

    clusters = average_linkage(
        len(faces),
        lambda left, right: face_similarity(faces[left][1], faces[right][1]),
        SAME_PERSON_SIMILARITY,
        may_join=in_different_pictures,
        checkpoint=checkpoint,
    )
    people: list[set[int]] = [set() for _ in faces_by_picture]
    person = 0
    for cluster in clusters:
        if len(cluster) < MIN_PERSON_FACES or (
            len(cluster) < MIN_UNQUESTIONED_PERSON_FACES
            and _cohesion([faces[member][1] for member in cluster]) < MIN_PERSON_COHESION
        ):
            continue
        for member in cluster:
            people[faces[member][0]].add(person)
        person += 1
    return [frozenset(found) for found in people]


def cast_similarity(left: frozenset[int], right: frozenset[int]) -> float:
    """Return the share of the people of two pictures that appear in both."""
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def average_linkage(
    count: int,
    score: Callable[[int, int], float],
    threshold: float,
    *,
    weights: Sequence[int] | None = None,
    may_join: Callable[[Sequence[int], Sequence[int]], bool] | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> list[list[int]]:
    """Cluster items 0..count-1, merging the closest pair of clusters first.

    Two clusters merge while their members score at least *threshold* against each other on
    average and *may_join* allows it. An item with a weight counts as that many identical
    items. Every item comes back, alone when it joined nothing, and clusters are in order of
    their first item.
    """
    # Sums of member-to-member scores between every two clusters, addressed by first item.
    sums = [array("d", [0.0]) * count for _ in range(count)]
    members: list[list[int]] = [[item] for item in range(count)]
    sizes = [1] * count if weights is None else list(weights)
    # Bumped whenever a cluster changes, so queued candidates of its former self are skipped.
    version = [0] * count
    candidates: list[tuple[float, int, int, int, int]] = []
    for left in range(count):
        if checkpoint is not None:
            checkpoint()
        for right in range(left + 1, count):
            value = score(left, right)
            sums[left][right] = sums[right][left] = value * sizes[left] * sizes[right]
            if value >= threshold:
                candidates.append((-value, left, right, 0, 0))
    heapq.heapify(candidates)

    while candidates:
        _negative_mean, left, right, left_version, right_version = heapq.heappop(candidates)
        if version[left] != left_version or version[right] != right_version:
            continue
        if may_join is not None and not may_join(members[left], members[right]):
            continue
        if checkpoint is not None:
            checkpoint()
        members[left].extend(members[right])
        members[right] = []
        version[left] += 1
        version[right] = -1
        sizes[left] += sizes[right]
        for other in range(count):
            if other == left or not members[other]:
                continue
            total = sums[left][other] + sums[right][other]
            sums[left][other] = sums[other][left] = total
            pairs = sizes[left] * sizes[other]
            if total >= threshold * pairs:
                first, second = (left, other) if left < other else (other, left)
                heapq.heappush(
                    candidates,
                    (-total / pairs, first, second, version[first], version[second]),
                )
    return [sorted(cluster) for cluster in members if cluster]


def _foreground_faces(faces: Sequence[FaceDescription]) -> list[FaceDescription]:
    if not faces:
        return []
    smallest = MIN_RELATIVE_FACE_SIZE * max(face.size for face in faces)
    return [face for face in faces if face.size >= smallest]


def _cohesion(faces: Sequence[FaceDescription]) -> float:
    """Return the average similarity between every two of *faces*."""
    count = len(faces)
    if count < 2:
        return 0.0
    total = [0.0] * len(faces[0].embedding)
    for face in faces:
        total = list(map(add, total, face.embedding))
    # Descriptions have unit length, so the squared length of their sum is the count plus
    # every pair's similarity counted twice.
    return (sum(value * value for value in total) - count) / (count * (count - 1))
