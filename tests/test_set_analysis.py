from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from main.core.models import (
    ConsolidationPlanEntry,
    DuplicateRuleset,
    SetAnalysisCluster,
    SetAnalysisMember,
    SetAnalysisOptions,
    SetAnalysisResult,
)
from main.core.services.file_move_service import execute_move_plan
from main.core.services.set_analysis import analyze_sets, build_set_consolidation_plan


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (16, 16), color)
    image.save(path)


class SetAnalysisTests(unittest.TestCase):
    def test_cross_set_duplicates_become_shared_best_and_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            set_1 = base / "set1"
            set_2 = base / "set2"
            _write_image(set_1 / "frame.png", (255, 0, 0))
            _write_image(set_2 / "frame copy.png", (255, 0, 0))

            result = analyze_sets(
                [set_1],
                [set_2],
                {"png"},
                SetAnalysisOptions(
                    include_near_duplicates=False,
                    ruleset=DuplicateRuleset(),
                ),
            )

            self.assertEqual(result.best_count, 1)
            self.assertEqual(result.exclusive_count, 0)
            self.assertEqual(result.duplicate_count, 1)
            self.assertEqual(len(result.clusters), 1)
            self.assertTrue(result.clusters[0].spans_both_sets)

    def test_same_set_duplicates_become_exclusive_survivor_plus_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            set_1 = base / "set1"
            set_2 = base / "set2"
            _write_image(set_1 / "a.png", (0, 255, 0))
            _write_image(set_1 / "a copy.png", (0, 255, 0))
            _write_image(set_2 / "b.png", (0, 0, 255))

            result = analyze_sets(
                [set_1],
                [set_2],
                {"png"},
                SetAnalysisOptions(
                    include_near_duplicates=False,
                    ruleset=DuplicateRuleset(),
                ),
            )

            self.assertEqual(result.best_count, 0)
            self.assertEqual(result.exclusive_count, 2)
            self.assertEqual(result.duplicate_count, 1)
            self.assertEqual(len(result.clusters), 2)
            self.assertTrue(any(not cluster.spans_both_sets for cluster in result.clusters))

    def test_consolidation_plan_resolves_flattened_name_conflicts(self) -> None:
        result = SetAnalysisResult(
            set1_source_folders=(Path("C:/set1"),),
            set2_source_folders=(Path("C:/set2"),),
            scanned_set1_paths=(Path("C:/set1/shared.png"),),
            scanned_set2_paths=(Path("C:/set2/shared.png"),),
            clusters=(
                SetAnalysisCluster(
                    members=(
                        SetAnalysisMember(
                            path=Path("C:/set1/shared.png"),
                            set_id=1,
                            classification="exclusive",
                        ),
                    ),
                    survivor_path=Path("C:/set1/shared.png"),
                    spans_both_sets=False,
                    reason="unmatched",
                ),
                SetAnalysisCluster(
                    members=(
                        SetAnalysisMember(
                            path=Path("C:/set2/shared.png"),
                            set_id=2,
                            classification="exclusive",
                        ),
                    ),
                    survivor_path=Path("C:/set2/shared.png"),
                    spans_both_sets=False,
                    reason="unmatched",
                ),
            ),
        )

        plan = build_set_consolidation_plan(result, Path("C:/dest"))

        self.assertEqual(len(plan.move_entries), 2)
        self.assertEqual(plan.conflict_count, 1)
        target_names = {entry.target_path.name for entry in plan.move_entries}
        self.assertIn("shared.png", target_names)
        self.assertIn("shared [Set 2].png", target_names)

    def test_execute_move_plan_moves_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source = base / "source.png"
            destination = base / "dest" / "source.png"
            _write_image(source, (128, 64, 32))

            result = execute_move_plan(
                [
                    ConsolidationPlanEntry(
                        source_path=source,
                        target_path=destination,
                        set_id=1,
                        classification="exclusive",
                    )
                ]
            )

            self.assertFalse(result.failures)
            self.assertTrue(destination.exists())
            self.assertFalse(source.exists())


if __name__ == "__main__":
    unittest.main()