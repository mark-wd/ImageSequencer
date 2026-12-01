from __future__ import annotations

import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from main.core.models import SetAnalysisCluster, SetAnalysisMember, SetAnalysisResult
from main.ui.dialogs import SET_ANALYSIS_PATH_ROLE, SetAnalysisResultsDialog


def _shared_cluster(survivor: Path, duplicate: Path) -> SetAnalysisCluster:
    return SetAnalysisCluster(
        members=(
            SetAnalysisMember(survivor, 1, "best", "exact_sha256", 1.0),
            SetAnalysisMember(duplicate, 2, "duplicate", "exact_sha256", 1.0),
        ),
        survivor_path=survivor,
        spans_both_sets=True,
        reason="exact_sha256",
    )


class SetAnalysisReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_survivor_can_be_swapped_in_every_cluster(self) -> None:
        clusters = (
            _shared_cluster(Path("set1/a.png"), Path("set2/a.png")),
            _shared_cluster(Path("set1/b.png"), Path("set2/b.png")),
        )
        result = SetAnalysisResult(
            set1_source_folders=(Path("set1"),),
            set2_source_folders=(Path("set2"),),
            scanned_set1_paths=tuple(cluster.members[0].path for cluster in clusters),
            scanned_set2_paths=tuple(cluster.members[1].path for cluster in clusters),
            clusters=clusters,
        )
        dialog = SetAnalysisResultsDialog(result)

        for cluster in clusters:
            duplicate_path = cluster.members[1].path
            for row in range(dialog._set_2_list.count()):
                item = dialog._set_2_list.item(row)
                if item.data(SET_ANALYSIS_PATH_ROLE) == str(duplicate_path):
                    dialog._set_2_list.setCurrentItem(item)
            dialog._swap_selected_item_into_final()

        plan = dialog.build_plan(Path("destination"))
        self.assertEqual(
            {entry.source_path for entry in plan.move_entries},
            {cluster.members[1].path for cluster in clusters},
        )
        dialog.deleteLater()
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
