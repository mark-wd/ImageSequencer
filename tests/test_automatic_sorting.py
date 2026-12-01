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
    ImageGroupingFeatures,
    _cluster_features,
    _order_group_indices,
    extract_image_grouping_features,
    grouping_similarity,
    overall_tone_similarity,
    suggest_image_groups,
)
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


if __name__ == "__main__":
    unittest.main()
