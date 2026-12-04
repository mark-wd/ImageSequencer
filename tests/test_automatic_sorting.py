from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from main.core.exceptions import OperationCancelledError
from main.core.models import AutomaticSortingOptions
from main.core.services.automatic_sorting import (
    GROUPING_THRESHOLDS,
    REASON_TONE_PROGRESSION,
    ImageGroupingFeatures,
    _cluster_features,
    _order_group_indices,
    _stitch_progressions,
    extract_image_grouping_features,
    grouping_similarity,
    overall_tone_similarity,
    suggest_image_groups,
)
from main.core.services.face_identity import FaceDescription
from main.core.services.image_feature_cache import CachedImageFeatureProvider


def _feature(path: Path, value: float = 0.5) -> ImageGroupingFeatures:
    return ImageGroupingFeatures(
        path=path,
        color_histogram=(1.0, 1.0, 1.0),
        spatial_rgb=(value,) * 9,
        spatial_luma=(value,) * 4,
        content_profile=(value,) * 4,
        edge_density=value / 4.0,
        aspect_ratio=1.0,
    )


class AutomaticSortingSimilarityTests(unittest.TestCase):
    def test_identical_features_have_full_similarity(self) -> None:
        left = _feature(Path("left.jpg"))
        right = _feature(Path("right.jpg"))

        self.assertAlmostEqual(grouping_similarity(left, right), 1.0)

    def test_capture_time_increases_affinity_for_same_visual_scene(self) -> None:
        left = replace(_feature(Path("left.jpg")), captured_at=1000.0)
        close = replace(_feature(Path("close.jpg")), captured_at=1100.0)
        distant = replace(_feature(Path("distant.jpg")), captured_at=200000.0)

        self.assertGreater(grouping_similarity(left, close), grouping_similarity(left, distant))

    def test_weak_bridge_does_not_merge_unrelated_ends(self) -> None:
        features = [_feature(Path(f"{name}.jpg")) for name in ("a", "b", "c")]
        scores = {
            ("a", "b"): 0.92,
            ("b", "c"): 0.90,
            ("a", "c"): 0.40,
        }

        def fake_similarity(left, right, **_kwargs):
            key = tuple(sorted((left.path.stem, right.path.stem)))
            return scores[key]

        with patch(
            "main.core.services.automatic_sorting.grouping_similarity",
            side_effect=fake_similarity,
        ):
            groups = _cluster_features(
                features,
                threshold=GROUPING_THRESHOLDS["balanced"],
                tone_rescue_margin=0.065,
                tone_rescue_threshold=0.90,
                use_capture_context=True,
                progress_callback=None,
                cancel_callback=None,
            )

        self.assertEqual(groups, [[0, 1]])


class AutomaticSortingIntragroupOrderTests(unittest.TestCase):
    @staticmethod
    def _scores_for_visual_chain(left, right, **_kwargs) -> float:
        pair = tuple(sorted((left.path.stem, right.path.stem)))
        strong_pairs = {("a", "b"), ("b", "c"), ("c", "d")}
        return 0.96 if pair in strong_pairs else 0.20

    def test_scrambled_group_is_arranged_for_adjacent_similarity(self) -> None:
        features = [
            _feature(Path(name))
            for name in ("a.jpg", "c.jpg", "b.jpg", "d.jpg")
        ]
        with patch(
            "main.core.services.automatic_sorting.grouping_similarity",
            side_effect=self._scores_for_visual_chain,
        ):
            ordered = _order_group_indices(
                [0, 1, 2, 3],
                features,
                use_capture_context=False,
            )

        self.assertEqual(ordered, [0, 2, 1, 3])
        self.assertEqual(set(ordered), {0, 1, 2, 3})

    def test_capture_time_orients_an_improved_visual_path(self) -> None:
        features = [
            replace(_feature(Path("a.jpg")), captured_at=300.0),
            replace(_feature(Path("c.jpg")), captured_at=100.0),
            replace(_feature(Path("b.jpg")), captured_at=200.0),
        ]
        with patch(
            "main.core.services.automatic_sorting.grouping_similarity",
            side_effect=self._scores_for_visual_chain,
        ):
            ordered = _order_group_indices(
                [0, 1, 2],
                features,
                use_capture_context=True,
            )

        self.assertEqual(ordered, [1, 2, 0])

    def test_sparse_capture_times_do_not_reverse_the_visual_path(self) -> None:
        features = [
            replace(_feature(Path("a.jpg")), captured_at=400.0),
            _feature(Path("c.jpg")),
            _feature(Path("b.jpg")),
            replace(_feature(Path("d.jpg")), captured_at=100.0),
        ]
        with patch(
            "main.core.services.automatic_sorting.grouping_similarity",
            side_effect=self._scores_for_visual_chain,
        ):
            ordered = _order_group_indices(
                [0, 1, 2, 3],
                features,
                use_capture_context=True,
            )

        self.assertEqual(ordered, [0, 2, 1, 3])

    def test_direction_follows_most_of_the_path_not_its_two_ends(self) -> None:
        features = [
            _feature(Path(name))
            for name in ("b.jpg", "c.jpg", "d.jpg", "e.jpg", "a.jpg")
        ]

        def scores_for_chain(left, right, **_kwargs) -> float:
            return 0.96 if abs(ord(left.path.stem) - ord(right.path.stem)) == 1 else 0.20

        with patch(
            "main.core.services.automatic_sorting.grouping_similarity",
            side_effect=scores_for_chain,
        ):
            ordered = _order_group_indices(
                [0, 1, 2, 3, 4],
                features,
                use_capture_context=False,
            )

        self.assertEqual(ordered, [4, 0, 1, 2, 3])

    def test_equal_affinities_preserve_discovery_order(self) -> None:
        features = [_feature(Path(f"{index}.jpg")) for index in range(4)]
        with patch(
            "main.core.services.automatic_sorting.grouping_similarity",
            return_value=0.85,
        ):
            ordered = _order_group_indices(
                [0, 1, 2, 3],
                features,
                use_capture_context=False,
            )

        self.assertEqual(ordered, [0, 1, 2, 3])

    def test_two_image_group_is_not_reordered(self) -> None:
        features = [_feature(Path("a.jpg")), _feature(Path("b.jpg"))]

        ordered = _order_group_indices(
            [0, 1],
            features,
            use_capture_context=True,
        )

        self.assertEqual(ordered, [0, 1])

    def test_intragroup_ordering_honors_cancellation(self) -> None:
        features = [_feature(Path(f"{index}.jpg")) for index in range(3)]

        with self.assertRaises(OperationCancelledError):
            _order_group_indices(
                [0, 1, 2],
                features,
                use_capture_context=False,
                cancel_callback=lambda: True,
            )

class _FixedPairScores:
    def __init__(self, score) -> None:
        self.score = score


class AutomaticSortingStitchTests(unittest.TestCase):
    def test_groups_cut_from_one_progression_are_joined_end_to_end(self) -> None:
        scores = _FixedPairScores(lambda left, right: 0.97 - (0.04 * abs(left - right)))

        stitched = _stitch_progressions([[3, 2, 1, 0], [4, 5, 6, 7]], 0.80, scores)

        self.assertEqual(len(stitched), 1)
        path, joined = stitched[0]
        self.assertTrue(joined)
        self.assertIn(path, ([0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]))

    def test_groups_that_merely_look_alike_stay_separate(self) -> None:
        def score(left: int, right: int) -> float:
            same_group = (left < 4) == (right < 4)
            return 0.97 - (0.04 * abs(left - right)) if same_group else 0.81

        paths = [[0, 1, 2, 3], [4, 5, 6, 7]]

        stitched = _stitch_progressions(paths, 0.80, _FixedPairScores(score))

        self.assertEqual(stitched, [(paths[0], False), (paths[1], False)])


class AutomaticSortingSubjectOrderTests(unittest.TestCase):
    SKIN = (224, 172, 140)
    BACKDROP = (186, 190, 198)
    POSES = ("down", "left", "right", "both")
    OPTIONS = AutomaticSortingOptions(grouping_strength="balanced", use_capture_context=False)

    @classmethod
    def _draw_figure(
        cls,
        image: Image.Image,
        center: int,
        shirt: tuple[int, int, int],
        covered: float,
        pose: str,
    ) -> None:
        """Draw a figure whose shirt covers the top *covered* share of its body."""
        drawing = ImageDraw.Draw(image)
        drawing.rectangle((center - 12, 44, center + 12, 112), fill=cls.SKIN)
        if covered > 0.0:
            drawing.rectangle((center - 13, 44, center + 13, 44 + int(68 * covered)), fill=shirt)
        drawing.ellipse((center - 9, 24, center + 9, 44), fill=cls.SKIN)
        if pose in ("left", "both"):
            drawing.rectangle((center - 44, 46, center - 14, 56), fill=cls.SKIN)
        if pose in ("right", "both"):
            drawing.rectangle((center + 14, 46, center + 44, 56), fill=cls.SKIN)
        if pose == "down":
            drawing.rectangle((center - 22, 46, center - 14, 92), fill=cls.SKIN)
            drawing.rectangle((center + 14, 46, center + 22, 92), fill=cls.SKIN)

    def test_subject_crossing_a_fixed_scene_is_ordered_along_its_movement(self) -> None:
        steps = [3, 0, 6, 2, 7, 1, 5, 4]
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            step_of = {}
            for number, step in enumerate(steps):
                image = Image.new("RGB", (160, 120), (120, 130, 150))
                drawing = ImageDraw.Draw(image)
                drawing.rectangle((0, 84, 160, 120), fill=(70, 80, 70))
                drawing.rectangle((8, 8, 52, 44), fill=(40, 120, 90))
                drawing.rectangle((96, 14, 150, 60), fill=(200, 190, 60))
                drawing.rectangle((60, 30, 84, 70), fill=(60, 60, 140))
                drawing.rectangle((10 + 18 * step, 56, 24 + 18 * step, 104), fill=(200, 40, 60))
                path = Path(temp_dir) / f"move-{number}.png"
                image.save(path)
                step_of[path] = step

            result = suggest_image_groups(list(step_of), self.OPTIONS)

        self.assertEqual(len(result.groups), 1)
        ordered_steps = [step_of[path] for path in result.groups[0].paths]
        self.assertIn(ordered_steps, (sorted(steps), sorted(steps, reverse=True)))

    def test_images_with_the_same_subject_colors_stay_together(self) -> None:
        shirts = {"white": (236, 236, 232), "black": (28, 28, 32), "red": (190, 40, 46)}
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            shirt_of = {}
            for pose, center in zip(self.POSES, (60, 100, 72, 88)):
                for name, color in shirts.items():
                    image = Image.new("RGB", (160, 120), self.BACKDROP)
                    self._draw_figure(image, center, color, 0.5, pose)
                    path = Path(temp_dir) / f"outfit-{len(shirt_of):02d}.png"
                    image.save(path)
                    shirt_of[path] = name

            result = suggest_image_groups(list(shirt_of), self.OPTIONS)

        self.assertEqual(len(result.groups), 1)
        ordered_shirts = [shirt_of[path] for path in result.groups[0].paths]
        self.assertEqual(len(ordered_shirts), len(shirt_of))
        changes = sum(1 for left, right in zip(ordered_shirts, ordered_shirts[1:]) if left != right)
        self.assertEqual(changes, len(shirts) - 1)

    def test_subject_tone_share_orders_frames_across_poses(self) -> None:
        covers = [0.4, 1.0, 0.0, 0.8, 0.2, 0.6, 0.9, 0.3]
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            cover_of = {}
            for number, covered in enumerate(covers):
                image = Image.new("RGB", (160, 120), self.BACKDROP)
                self._draw_figure(image, 80, (150, 150, 156), covered, self.POSES[number % 4])
                path = Path(temp_dir) / f"exposure-{number}.png"
                image.save(path)
                cover_of[path] = covered

            result = suggest_image_groups(list(cover_of), self.OPTIONS)

        self.assertEqual(len(result.groups), 1)
        ordered_covers = [cover_of[path] for path in result.groups[0].paths]
        self.assertEqual(ordered_covers, sorted(covers, reverse=True))


class AutomaticSortingContentTypeTests(unittest.TestCase):
    CHARACTERS = {
        "sun": ((230, 200, 90), (200, 40, 50)),
        "sea": ((40, 170, 160), (40, 70, 190)),
        "rose": ((240, 130, 180), (60, 160, 80)),
    }

    @staticmethod
    def _draw_character(
        image: Image.Image,
        center: int,
        scale: float,
        hair: tuple[int, int, int],
        skirt: tuple[int, int, int],
    ) -> None:
        def box(left: float, top: float, right: float, bottom: float) -> tuple[int, ...]:
            return (
                int(center + (left * scale)),
                int(60 + (top * scale)),
                int(center + (right * scale)),
                int(60 + (bottom * scale)),
            )

        drawing = ImageDraw.Draw(image)
        drawing.rectangle(box(-12, -20, 12, 10), fill=(240, 240, 236))
        drawing.rectangle(box(-16, 10, 16, 28), fill=skirt)
        drawing.rectangle(box(-8, 28, 8, 52), fill=(224, 172, 140))
        drawing.ellipse(box(-9, -42, 9, -22), fill=(224, 172, 140))
        drawing.rectangle(box(-12, -48, 12, -36), fill=hair)

    def _save_shoot(self, root: Path) -> dict[Path, frozenset[str]]:
        """Save solo pictures of each character in mixed order, plus pictures of two."""
        shown: dict[Path, frozenset[str]] = {}

        def save(*placed: tuple[str, int, float]) -> None:
            image = Image.new("RGB", (160, 120), (16, 16, 18))
            for name, center, scale in placed:
                self._draw_character(image, center, scale, *self.CHARACTERS[name])
            path = root / f"shot-{len(shown):02d}.png"
            image.save(path)
            shown[path] = frozenset(name for name, _center, _scale in placed)

        for center, scale in ((70, 1.0), (96, 0.8), (60, 0.8), (88, 1.0)):
            for name in self.CHARACTERS:
                save((name, center, scale))
        save(("sun", 50, 0.9), ("sea", 110, 0.9))
        save(("sun", 56, 0.8), ("sea", 104, 0.8))
        return shown

    def test_people_content_separates_pictures_by_who_is_in_them(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            shown = self._save_shoot(Path(temp_dir))

            result = suggest_image_groups(
                list(shown),
                AutomaticSortingOptions(use_capture_context=False, content_type="people"),
            )

        self.assertEqual({path for group in result.groups for path in group.paths}, set(shown))
        self.assertGreaterEqual(len(result.groups), len(self.CHARACTERS))
        for group in result.groups:
            alone = {shown[path] for path in group.paths if len(shown[path]) == 1}
            self.assertLessEqual(len(alone), 1)

    @staticmethod
    def _face(person: int, face_tone_share: float | None = None) -> FaceDescription:
        embedding = [0.0] * 8
        embedding[person] = 1.0
        return FaceDescription(size=0.2, embedding=tuple(embedding), face_tone_share=face_tone_share)

    def test_people_content_groups_by_recognized_faces_where_colors_match(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            faces: dict[Path, tuple[FaceDescription, ...]] = {}
            for number in range(10):
                image = Image.new("RGB", (160, 120), (16, 16, 18))
                self._draw_character(image, 50 + (6 * number), 1.0, *self.CHARACTERS["sun"])
                path = root / f"twin-{number:02d}.png"
                image.save(path)
                # Two people dressed alike take turns, and the last two pictures show both.
                faces[path] = (
                    (self._face(0), self._face(1)) if number >= 8 else (self._face(number % 2),)
                )

            result = suggest_image_groups(
                list(faces),
                AutomaticSortingOptions(use_capture_context=False, content_type="people"),
                face_provider=faces.__getitem__,
            )

        shown_together: dict[tuple[FaceDescription, ...], set[Path]] = {}
        for path, described in faces.items():
            shown_together.setdefault(described, set()).add(path)
        self.assertCountEqual(
            [set(group.paths) for group in result.groups],
            list(shown_together.values()),
        )

    def test_people_content_adds_a_faceless_picture_to_the_person_it_matches_in_color(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            faces: dict[Path, tuple[FaceDescription, ...]] = {}
            character_of: dict[Path, str] = {}
            for number in range(10):
                name = ("sun", "sea")[number % 2]
                image = Image.new("RGB", (160, 120), (16, 16, 18))
                self._draw_character(image, 56 + (5 * number), 1.0, *self.CHARACTERS[name])
                path = root / f"shot-{number:02d}.png"
                image.save(path)
                character_of[path] = name
                # The last picture of each character has no readable face.
                faces[path] = () if number >= 8 else (self._face(number % 2),)

            result = suggest_image_groups(
                list(faces),
                AutomaticSortingOptions(use_capture_context=False, content_type="people"),
                face_provider=faces.__getitem__,
            )

        self.assertCountEqual(
            [set(group.paths) for group in result.groups],
            [
                {path for path, shown in character_of.items() if shown == name}
                for name in ("sun", "sea")
            ],
        )

    def _sort_one_person(self, face_tone_share: list[float]) -> tuple[list[float], tuple[str, ...]]:
        """Sort look-alike pictures of one person; return their readings in the order given."""
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            faces: dict[Path, tuple[FaceDescription, ...]] = {}
            for number, reading in enumerate(face_tone_share):
                image = Image.new("RGB", (160, 120), (16, 16, 18))
                self._draw_character(image, 80, 1.0, *self.CHARACTERS["sun"])
                path = root / f"shot-{number:02d}.png"
                image.save(path)
                faces[path] = (self._face(0, face_tone_share=reading),)

            result = suggest_image_groups(
                list(faces),
                AutomaticSortingOptions(use_capture_context=False, content_type="people"),
                face_provider=faces.__getitem__,
            )

        self.assertEqual(len(result.groups), 1)
        group = result.groups[0]
        return [faces[path][0].face_tone_share for path in group.paths], group.reasons

    def test_people_content_orders_portraits_by_distinct_tone_shares(self) -> None:
        face_tone_share = [0.6, 0.1, 0.9, 0.3, 0.8, 0.2, 0.7, 0.4]

        ordered, reasons = self._sort_one_person(face_tone_share)

        self.assertEqual(ordered, sorted(face_tone_share))
        self.assertIn(REASON_TONE_PROGRESSION, reasons)

    def test_people_content_ignores_small_variations_in_tone_share(self) -> None:
        face_tone_share = [0.2, 0.1, 0.22, 0.12, 0.18, 0.14, 0.24, 0.16]

        ordered, reasons = self._sort_one_person(face_tone_share)

        self.assertNotEqual(ordered, sorted(face_tone_share))
        self.assertNotIn(REASON_TONE_PROGRESSION, reasons)

    def test_general_content_keeps_the_scene_as_one_group(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            shown = self._save_shoot(Path(temp_dir))

            result = suggest_image_groups(
                list(shown),
                AutomaticSortingOptions(use_capture_context=False, content_type="general"),
            )

        self.assertEqual(len(result.groups), 1)
        self.assertEqual(set(result.groups[0].paths), set(shown))

    def test_animation_content_does_not_order_by_skin_tone_coverage(self) -> None:
        covers = [0.4, 1.0, 0.0, 0.8, 0.2, 0.6, 0.9, 0.3]
        scene = AutomaticSortingSubjectOrderTests
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            paths = []
            for number, covered in enumerate(covers):
                image = Image.new("RGB", (160, 120), scene.BACKDROP)
                scene._draw_figure(image, 80, (150, 150, 156), covered, scene.POSES[number % 4])
                paths.append(Path(temp_dir) / f"exposure-{number}.png")
                image.save(paths[-1])

            general = suggest_image_groups(paths, scene.OPTIONS)
            animation = suggest_image_groups(
                paths,
                AutomaticSortingOptions(use_capture_context=False, content_type="animation"),
            )

        self.assertIn(REASON_TONE_PROGRESSION, general.groups[0].reasons)
        for group in animation.groups:
            self.assertNotIn(REASON_TONE_PROGRESSION, group.reasons)


class AutomaticSortingToneRescueTests(unittest.TestCase):
    def test_tone_rescue_does_not_bridge_a_base_incompatible_image(self) -> None:
        features = [
            replace(
                _feature(Path(f"{name}.jpg")),
                tone_chroma=(164.0, 148.0),
                tone_strength=0.45,
            )
            for name in ("a", "b", "c")
        ]
        scores = {
            ("a", "b"): 0.75,
            ("b", "c"): 0.75,
            ("a", "c"): 0.50,
        }

        def fake_similarity(left, right, **_kwargs):
            key = tuple(sorted((left.path.stem, right.path.stem)))
            return scores[key]

        with patch(
            "main.core.services.automatic_sorting.grouping_similarity",
            side_effect=fake_similarity,
        ):
            groups = _cluster_features(
                features,
                threshold=GROUPING_THRESHOLDS["balanced"],
                tone_rescue_margin=0.065,
                tone_rescue_threshold=0.90,
                use_capture_context=True,
                progress_callback=None,
                cancel_callback=None,
            )

        self.assertEqual(groups, [[0, 1]])


class AutomaticSortingServiceTests(unittest.TestCase):
    @staticmethod
    def _save_toned_image(path: Path, color: tuple[int, int, int], shape: str) -> None:
        image = Image.new("RGB", (180, 120), color)
        drawing = ImageDraw.Draw(image)
        if shape == "rectangle":
            drawing.rectangle((15, 18, 85, 105), fill=(225, 215, 230))
        elif shape == "circle":
            drawing.ellipse((75, 15, 165, 105), fill=(35, 28, 42))
        image.save(path)

    def test_strong_purple_tone_rescues_a_near_threshold_pair_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            purple_base = root / "purple-base.png"
            purple_light = root / "purple-light.png"
            blue_control = root / "blue-control.png"
            self._save_toned_image(purple_base, (112, 55, 150), "rectangle")
            self._save_toned_image(purple_light, (168, 105, 205), "circle")
            self._save_toned_image(blue_control, (35, 78, 172), "circle")

            purple_base_features = extract_image_grouping_features(purple_base)
            purple_light_features = extract_image_grouping_features(purple_light)
            blue_features = extract_image_grouping_features(blue_control)

            self.assertLess(
                grouping_similarity(
                    purple_base_features,
                    purple_light_features,
                    use_capture_context=False,
                ),
                GROUPING_THRESHOLDS["balanced"],
            )
            self.assertGreater(
                overall_tone_similarity(purple_base_features, purple_light_features),
                0.90,
            )
            self.assertLess(
                overall_tone_similarity(purple_base_features, blue_features),
                0.90,
            )

            result = suggest_image_groups(
                [purple_base, purple_light, blue_control],
                AutomaticSortingOptions(grouping_strength="balanced", use_capture_context=False),
            )

            self.assertEqual(len(result.groups), 1)
            self.assertEqual(result.groups[0].paths, (purple_base, purple_light))
            self.assertIn("strong shared overall tone", result.groups[0].reasons)
            self.assertEqual(result.uncertain_paths, (blue_control,))

    def test_neutral_images_do_not_produce_reliable_tone_evidence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            left_path = root / "gray-1.png"
            right_path = root / "gray-2.png"
            Image.new("RGB", (40, 40), (120, 120, 120)).save(left_path)
            Image.new("RGB", (40, 40), (180, 180, 180)).save(right_path)

            left = extract_image_grouping_features(left_path)
            right = extract_image_grouping_features(right_path)

            self.assertEqual(overall_tone_similarity(left, right), 0.0)

    def test_groups_similarly_colored_images_and_leaves_outlier_uncertain(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            paths = [root / name for name in ("red-1.png", "red-2.png", "blue.png")]
            Image.new("RGB", (80, 60), (220, 30, 30)).save(paths[0])
            Image.new("RGB", (80, 60), (235, 45, 40)).save(paths[1])
            Image.new("RGB", (80, 60), (25, 80, 225)).save(paths[2])

            result = suggest_image_groups(
                paths,
                AutomaticSortingOptions(grouping_strength="balanced", use_capture_context=False),
            )

            self.assertEqual(len(result.groups), 1)
            self.assertEqual(result.groups[0].paths, tuple(paths[:2]))
            self.assertEqual(result.uncertain_paths, (paths[2],))

    def test_grouping_strengths_are_monotonic(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            paths = [root / f"image-{index}.png" for index in range(4)]
            colors = ((220, 30, 30), (235, 45, 40), (25, 80, 225), (35, 90, 235))
            for path, color in zip(paths, colors):
                Image.new("RGB", (80, 60), color).save(path)

            grouped_counts = []
            for strength in ("tight", "balanced", "broad"):
                result = suggest_image_groups(
                    paths,
                    AutomaticSortingOptions(grouping_strength=strength, use_capture_context=False),
                )
                grouped_counts.append(result.grouped_count)

            self.assertEqual(grouped_counts, sorted(grouped_counts))

    def test_corrupt_images_are_skipped_individually(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            valid_path = root / "valid.png"
            corrupt_path = root / "corrupt.png"
            Image.new("RGB", (20, 20), "green").save(valid_path)
            corrupt_path.write_bytes(b"not an image")

            result = suggest_image_groups([valid_path, corrupt_path])

            self.assertEqual(result.analyzed_count, 1)
            self.assertEqual(result.uncertain_paths, (valid_path,))
            self.assertEqual(result.skipped_paths, (corrupt_path,))

    def test_capture_time_comes_from_camera_original_not_last_edit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            image_path = Path(temp_dir) / "photo.jpg"
            exif = Image.Exif()
            exif[0x0132] = "2024:06:01 18:30:00"  # DateTime: rewritten by editors
            exif[0x8769] = {0x9003: "2020:05:05 05:05:05"}  # Exif IFD DateTimeOriginal
            Image.new("RGB", (24, 16), "orange").save(image_path, exif=exif.tobytes())

            features = extract_image_grouping_features(image_path)

            self.assertEqual(features.captured_at, datetime(2020, 5, 5, 5, 5, 5).timestamp())

    def test_cancellation_is_propagated(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            path = Path(temp_dir) / "image.png"
            Image.new("RGB", (20, 20), "green").save(path)

            with self.assertRaises(OperationCancelledError):
                suggest_image_groups([path], cancel_callback=lambda: True)

    def test_results_are_deterministic_and_preserve_input_order(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            paths = [root / f"photo-{index}.png" for index in range(3)]
            for index, path in enumerate(paths):
                Image.new("RGB", (80, 60), (220 + index, 30 + index, 30)).save(path)

            first = suggest_image_groups(paths)
            second = suggest_image_groups(paths)

            self.assertEqual(first, second)
            self.assertEqual(first.groups[0].paths, tuple(paths))


class AutomaticSortingCacheTests(unittest.TestCase):
    def test_cached_features_are_reused_until_the_image_changes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            image_path = root / "image.png"
            database_path = root / "features.sqlite3"
            Image.new("RGB", (20, 20), "red").save(image_path)

            provider = CachedImageFeatureProvider(database_path)
            original = provider(image_path)
            provider.close()

            provider = CachedImageFeatureProvider(database_path)
            with patch(
                "main.core.services.image_feature_cache.extract_image_grouping_features",
                side_effect=AssertionError("cache miss"),
            ):
                cached = provider(image_path)
            provider.close()

            self.assertEqual(cached, original)

            Image.new("RGB", (24, 20), "blue").save(image_path)
            provider = CachedImageFeatureProvider(database_path)
            refreshed = provider(image_path)
            provider.close()

            self.assertNotEqual(refreshed.spatial_rgb, original.spatial_rgb)

    def test_described_faces_are_cached_and_unreadable_faces_are_asked_for_again(self) -> None:
        described = (FaceDescription(size=0.25, embedding=(0.6, 0.8)),)
        with tempfile.TemporaryDirectory(prefix="image-sequencer-tests-") as temp_dir:
            root = Path(temp_dir)
            image_path = root / "image.png"
            database_path = root / "features.sqlite3"
            Image.new("RGB", (20, 20), "red").save(image_path)
            reader = "main.core.services.image_feature_cache.describe_faces"

            provider = CachedImageFeatureProvider(database_path)
            with patch(reader, return_value=None):
                unreadable = provider.faces(image_path)
            with patch(reader, return_value=described):
                first = provider.faces(image_path)
            provider.close()

            provider = CachedImageFeatureProvider(database_path)
            with patch(reader, side_effect=AssertionError("cache miss")):
                cached = provider.faces(image_path)
            provider.close()

        self.assertIsNone(unreadable)
        self.assertEqual(first, described)
        self.assertEqual(cached, described)


if __name__ == "__main__":
    unittest.main()
