"""Shared background worker primitives and workflow-specific workers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot

from .app_paths import automatic_sorting_cache_path
from .exceptions import OperationCancelledError
from .models import (
    AutomaticSortingOptions,
    AutomaticSortingResult,
    BulkDedupeOptions,
    ConsolidationPlanEntry,
    RenameOperationResult,
    RenamePlanEntry,
    SetAnalysisOptions,
    SetAnalysisResult,
)
from .services.automatic_sorting import suggest_image_groups
from .services.bulk_duplicate_finder import BulkDuplicateScanResult, scan_bulk_duplicate_groups
from .services.duplicate_finder import DuplicateScanResult, find_duplicate_groups
from .services.file_move_service import MoveBatchResult, execute_move_plan
from .services.image_feature_cache import CachedImageFeatureProvider
from .services.image_discovery import discover_paths
from .services.rename_executor import execute_rename_plan
from .services.set_analysis import analyze_sets
from .services.trash_service import TrashBatchResult, move_paths_to_trash


@dataclass(frozen=True)
class FolderLoadResult:
    folder: Path
    image_paths: list[Path]
    video_paths: list[Path]


class BaseWorker(QObject):
    """Run one job on a worker thread and report it through exactly one terminal signal.

    Subclasses implement ``_execute``. Its return value is emitted through ``finished``;
    raising ``OperationCancelledError`` emits ``cancelled`` and any other exception ``error``.
    """

    progress = Signal(object)
    error = Signal(str)
    finished = Signal(object)
    cancelled = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._cancel_event = Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def is_cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    @Slot()
    def run(self) -> None:
        try:
            result = self._execute()
        except OperationCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.error.emit(str(exc))
        else:
            self.finished.emit(result)

    def _execute(self) -> object:
        raise NotImplementedError

    def _emit_phase_progress(self, phase: str, current: int, total: int) -> None:
        self.progress.emit({"phase": phase, "current": current, "total": total})


class FolderLoadWorker(BaseWorker):
    def __init__(
        self,
        folder: Path,
        image_formats: set[str],
        video_formats: set[str],
        recursive: bool,
        max_count: int,
        include_videos: bool,
    ) -> None:
        super().__init__()
        self.folder = folder
        self.image_formats = image_formats
        self.video_formats = video_formats
        self.recursive = recursive
        self.max_count = max_count
        self.include_videos = include_videos

    def _execute(self) -> FolderLoadResult:
        image_paths = self._discover(self.image_formats, "image_scan")
        video_paths = self._discover(self.video_formats, "video_scan") if self.include_videos else []
        self.progress.emit({"phase": "finalizing"})
        return FolderLoadResult(
            folder=self.folder,
            image_paths=image_paths,
            video_paths=video_paths,
        )

    def _discover(self, formats: set[str], phase: str) -> list[Path]:
        return discover_paths(
            self.folder,
            formats,
            recursive=self.recursive,
            max_count=self.max_count,
            progress_callback=lambda scanned, matched: self.progress.emit(
                {"phase": phase, "scanned": scanned, "matched": matched}
            ),
            progress_interval=500,
            cancel_callback=self.is_cancel_requested,
        )


class AutomaticSortingWorker(BaseWorker):
    def __init__(self, paths: list[Path], options: AutomaticSortingOptions) -> None:
        super().__init__()
        self.paths = paths
        self.options = options

    def _execute(self) -> AutomaticSortingResult:
        feature_provider = CachedImageFeatureProvider(automatic_sorting_cache_path())
        try:
            return suggest_image_groups(
                self.paths,
                self.options,
                feature_provider=feature_provider,
                face_provider=feature_provider.faces,
                progress_callback=self._emit_phase_progress,
                cancel_callback=self.is_cancel_requested,
            )
        finally:
            feature_provider.close()


class DuplicateScanWorker(BaseWorker):
    def __init__(
        self,
        paths: list[Path],
        confidence_threshold: float,
        include_near_duplicates: bool,
        max_pairwise_checks: int,
    ) -> None:
        super().__init__()
        self.paths = paths
        self.confidence_threshold = confidence_threshold
        self.include_near_duplicates = include_near_duplicates
        self.max_pairwise_checks = max_pairwise_checks

    def _execute(self) -> DuplicateScanResult:
        return find_duplicate_groups(
            self.paths,
            confidence_threshold=self.confidence_threshold,
            include_near_duplicates=self.include_near_duplicates,
            max_pairwise_checks=self.max_pairwise_checks,
            progress_callback=self._emit_phase_progress,
            cancel_callback=self.is_cancel_requested,
        )


class BulkDuplicateScanWorker(BaseWorker):
    def __init__(
        self,
        source_folders: list[Path],
        supported_formats: set[str],
        options: BulkDedupeOptions,
    ) -> None:
        super().__init__()
        self.source_folders = source_folders
        self.supported_formats = supported_formats
        self.options = options

    def _execute(self) -> BulkDuplicateScanResult:
        return scan_bulk_duplicate_groups(
            self.source_folders,
            self.supported_formats,
            self.options,
            progress_callback=self.progress.emit,
            cancel_callback=self.is_cancel_requested,
        )


class SetAnalysisWorker(BaseWorker):
    def __init__(
        self,
        set_1_folders: list[Path],
        set_2_folders: list[Path],
        supported_formats: set[str],
        options: SetAnalysisOptions,
    ) -> None:
        super().__init__()
        self.set_1_folders = set_1_folders
        self.set_2_folders = set_2_folders
        self.supported_formats = supported_formats
        self.options = options

    def _execute(self) -> SetAnalysisResult:
        return analyze_sets(
            self.set_1_folders,
            self.set_2_folders,
            self.supported_formats,
            self.options,
            progress_callback=self.progress.emit,
            cancel_callback=self.is_cancel_requested,
        )


class TrashPathsWorker(BaseWorker):
    def __init__(self, paths: list[Path]) -> None:
        super().__init__()
        self.paths = paths

    def _execute(self) -> TrashBatchResult:
        result = move_paths_to_trash(
            self.paths,
            progress_callback=lambda current, total: self._emit_phase_progress("trash", current, total),
            cancel_callback=self.is_cancel_requested,
        )
        # A cancelled batch that already trashed files is delivered as a result so the
        # listener can drop those files from its own state.
        if result.cancelled and not result.moved_paths:
            raise OperationCancelledError()
        return result


class MovePlanWorker(BaseWorker):
    def __init__(self, entries: list[ConsolidationPlanEntry]) -> None:
        super().__init__()
        self.entries = entries

    def _execute(self) -> MoveBatchResult:
        return execute_move_plan(
            self.entries,
            progress_callback=lambda current, total: self._emit_phase_progress("move", current, total),
            cancel_callback=self.is_cancel_requested,
        )


class RenameExecutionWorker(BaseWorker):
    def __init__(
        self,
        plan: list[RenamePlanEntry],
        rollback_dir: Path | None,
        write_rollback_manifest: bool,
    ) -> None:
        super().__init__()
        self.plan = plan
        self.rollback_dir = rollback_dir
        self.write_rollback_manifest = write_rollback_manifest

    def _execute(self) -> RenameOperationResult:
        result = execute_rename_plan(
            self.plan,
            rollback_dir=self.rollback_dir,
            write_rollback_manifest=self.write_rollback_manifest,
            progress_callback=self._emit_phase_progress,
            cancel_callback=self.is_cancel_requested,
        )
        # A cancel that left files under temporary names is delivered as a failed result so
        # the rollback problems reach the user.
        if result.cancelled and not result.rollback_errors:
            raise OperationCancelledError()
        return result
