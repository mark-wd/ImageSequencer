"""Domain models for Image Sequencer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ImageItem:
    path: Path

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def extension(self) -> str:
        return self.path.suffix.lower().lstrip(".")


@dataclass(frozen=True)
class RenamePlanEntry:
    source_path: Path
    target_path: Path
    order_index: int


@dataclass(frozen=True)
class RenameOperationResult:
    success: bool
    renamed_count: int
    message: str
    rollback_manifest: Path | None = None
    cancelled: bool = False
    # Files that could not be returned to their original names after a failure or cancel.
    rollback_errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class DuplicateRuleset:
    """Deterministic keeper-selection preferences shared by all dedupe flows."""

    prefer_numbered_sequence: bool = True
    prefer_higher_resolution: bool = True
    prefer_less_lossy_compression: bool = True
    prefer_larger_file_size: bool = True


@dataclass(frozen=True)
class BulkDedupeOptions:
    recursive: bool = True
    include_near_duplicates: bool = True
    confidence_threshold: float = 0.97
    max_total_files: int = 250_000
    max_pairwise_checks: int = 5_000_000
    ruleset: DuplicateRuleset = field(default_factory=DuplicateRuleset)


@dataclass(frozen=True)
class AutomaticSortingOptions:
    grouping_strength: str = "balanced"
    use_capture_context: bool = True
    # "general", "people", or "animation": what the images mostly show, which decides the
    # evidence used to split and order groups.
    content_type: str = "general"


@dataclass(frozen=True)
class SuggestedImageGroup:
    paths: tuple[Path, ...]
    confidence: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class AutomaticSortingResult:
    groups: tuple[SuggestedImageGroup, ...]
    uncertain_paths: tuple[Path, ...]
    skipped_paths: tuple[Path, ...]
    analyzed_count: int

    @property
    def grouped_count(self) -> int:
        return sum(len(group.paths) for group in self.groups)


@dataclass(frozen=True)
class SetAnalysisOptions:
    recursive: bool = True
    include_near_duplicates: bool = True
    confidence_threshold: float = 0.97
    max_total_files: int = 250_000
    max_pairwise_checks: int = 5_000_000
    ruleset: DuplicateRuleset = field(default_factory=DuplicateRuleset)


@dataclass(frozen=True)
class SetAnalysisMember:
    path: Path
    set_id: int
    classification: str
    cluster_reason: str = ""
    confidence: float = 0.0


@dataclass(frozen=True)
class SetAnalysisCluster:
    members: tuple[SetAnalysisMember, ...]
    survivor_path: Path
    spans_both_sets: bool
    reason: str
    survivor_reason: str = ""
    confidence: float = 0.0

    @property
    def duplicate_paths(self) -> tuple[Path, ...]:
        return tuple(member.path for member in self.members if member.classification == "duplicate")


@dataclass(frozen=True)
class SetAnalysisResult:
    set1_source_folders: tuple[Path, ...]
    set2_source_folders: tuple[Path, ...]
    scanned_set1_paths: tuple[Path, ...]
    scanned_set2_paths: tuple[Path, ...]
    clusters: tuple[SetAnalysisCluster, ...]
    duplicate_scan_truncated: bool = False
    truncated_by_file_limit: bool = False

    @property
    def scanned_paths(self) -> tuple[Path, ...]:
        return self.scanned_set1_paths + self.scanned_set2_paths

    @property
    def best_count(self) -> int:
        return sum(
            1
            for cluster in self.clusters
            for member in cluster.members
            if member.classification == "best"
        )

    @property
    def exclusive_count(self) -> int:
        return sum(
            1
            for cluster in self.clusters
            for member in cluster.members
            if member.classification == "exclusive"
        )

    @property
    def duplicate_count(self) -> int:
        return sum(
            1
            for cluster in self.clusters
            for member in cluster.members
            if member.classification == "duplicate"
        )


@dataclass(frozen=True)
class ConsolidationPlanEntry:
    source_path: Path
    target_path: Path
    set_id: int
    classification: str
    target_name_changed: bool = False


@dataclass(frozen=True)
class ConsolidationPlan:
    destination_folder: Path
    move_entries: tuple[ConsolidationPlanEntry, ...]
    trash_paths: tuple[Path, ...]
    conflict_count: int = 0
