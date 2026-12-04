from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from main.core.services.face_identity import FaceDescription, describe_faces
from main.core.services.people_recognition import (
    MIN_PERSON_FACES,
    MIN_UNQUESTIONED_PERSON_FACES,
    recognize_people,
)

# Makes two variations of one person match at 0.36, as unclear faces do.
_LOOSE_MATCH = 4 / 3


def _face(person: int, variation: int, size: float = 0.2, stray: float = 0.3) -> FaceDescription:
    """Describe a face of *person*; the larger *stray*, the less its variations match."""
    embedding = [0.0] * 16
    embedding[person] = 1.0
    embedding[8 + (variation % 8)] = stray
    length = math.sqrt(sum(value * value for value in embedding))
    return FaceDescription(size=size, embedding=tuple(value / length for value in embedding))


class RecognizePeopleTests(unittest.TestCase):
    def test_a_recurring_face_is_the_same_person_in_every_picture(self) -> None:
        pictures = [(_face(person, shot),) for person in (0, 1) for shot in range(4)]

        people = recognize_people(pictures)

        self.assertEqual(len(set(people[:4])), 1)
        self.assertEqual(len(set(people[4:])), 1)
        self.assertEqual(len(people[0]), 1)
        self.assertNotEqual(people[0], people[4])

    def test_a_picture_of_two_people_shows_both(self) -> None:
        pictures = [(_face(person, shot),) for person in (0, 1) for shot in range(3)]
        pictures.append((_face(0, 5), _face(1, 5)))

        people = recognize_people(pictures)

        self.assertEqual(people[-1], people[0] | people[3])

    def test_two_faces_in_one_picture_are_never_the_same_person(self) -> None:
        pictures = [(_face(0, shot),) for shot in range(4)]
        pictures.append((_face(0, 5), _face(0, 6)))

        people = recognize_people(pictures)

        self.assertEqual(people[-1], people[0])
        self.assertEqual(len(people[-1]), 1)

    def test_a_face_seen_too_rarely_is_nobody(self) -> None:
        pictures = [(_face(0, shot),) for shot in range(MIN_PERSON_FACES - 1)]

        self.assertEqual(recognize_people(pictures), [frozenset()] * len(pictures))

    def test_loosely_matching_faces_are_a_person_only_when_there_are_many(self) -> None:
        def pictures(count: int) -> list[tuple[FaceDescription, ...]]:
            return [(_face(0, shot, stray=_LOOSE_MATCH),) for shot in range(count)]

        few = recognize_people(pictures(MIN_PERSON_FACES))
        many = recognize_people(pictures(MIN_UNQUESTIONED_PERSON_FACES))

        self.assertEqual(few, [frozenset()] * len(few))
        self.assertEqual(len(set(many)), 1)
        self.assertEqual(len(many[0]), 1)

    def test_small_faces_behind_a_large_one_are_left_out(self) -> None:
        pictures = [(_face(0, shot), _face(1, shot, size=0.02)) for shot in range(4)]

        people = recognize_people(pictures)

        self.assertEqual(len(people[0]), 1)
        self.assertEqual(len(set(people)), 1)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV is not installed")
class DescribeFacesTests(unittest.TestCase):
    def test_the_bundled_models_read_an_image_without_faces(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            path = Path(temp_dir) / "blank.png"
            Image.new("RGB", (320, 240), (120, 130, 140)).save(path)

            self.assertEqual(describe_faces(path), ())


if __name__ == "__main__":
    unittest.main()
