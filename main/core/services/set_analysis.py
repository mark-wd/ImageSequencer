"""Two-set comparison and consolidation planning built on the shared duplicate kernel."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..models import (
    ConsolidationPlan,
    ConsolidationPlanEntry,
    SetAnalysisCluster,
    SetAnalysisMember,
    SetAnalysisOptions,
    SetAnalysisResult,
)
from ..path_utils import normalized_path_key, paths_match, stable_path_sort_key
from .duplicate_finder import find_duplicate_groups
from .image_discovery import collect_source_paths, normalize_source_folders


def analyze_sets(
    set_1_folders: list[Path],
    set_2_folders: list[Path],
    supported_formats: set[str],
    options: SetAnalysisOptions,
    progress_callback: Callable[[dict[str, int | str]], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> SetAnalysisResult:
    """Analyze two sets of folders and classify best, exclusive, and duplicate files."""
    normalized_set_1 = normalize_source_folders(set_1_folders)
    normalized_set_2 = normalize_source_folders(set_2_folders)

    max_total_files = max(0, int(options.max_total_files))
    # Shared between both sets so a file reachable from each is attributed to Set 1 only.
    seen_keys: set[str] = set()

    def collect(folders: list[Path], set_id: int, already_collected_count: int) -> tuple[list[Path], bool]:
        return collect_source_paths(
            folders,
            supported_formats,
            recursive=bool(options.recursive),
            max_total_files=max_total_files,
            seen_keys=seen_keys,
            already_collected_count=already_collected_count,
            folder_callback=(
                None
                if progress_callback is None
                else lambda folder_index, total_sources, folder: progress_callback(
                    {
                        "phase": "set_analysis_folder_scan",
                        "set_id": set_id,
                        "current": folder_index,
                        "total": total_sources,
                        "folder": str(folder),
                    }
                )
            ),
            cancel_callback=cancel_callback,
        )

    collected_set_1, truncated_set_1 = collect(normalized_set_1, 1, 0)
    collected_set_2, truncated_set_2 = collect(normalized_set_2, 2, len(collected_set_1))

    truncated_by_file_limit = truncated_set_1 or truncated_set_2
    combined_paths = [*collected_set_1, *collected_set_2]
    membership_by_key = {
        **{str(path): 1 for path in collected_set_1},
        **{str(path): 2 for path in collected_set_2},
    }

    duplicate_scan = find_duplicate_groups(
        combined_paths,
        confidence_threshold=options.confidence_threshold,
        include_near_duplicates=options.include_near_duplicates,
        max_pairwise_checks=options.max_pairwise_checks,
        ruleset=options.ruleset,
        progress_callback=(
            None
            if progress_callback is None
            else lambda phase, current, total: progress_callback(
                {
                    "phase": f"set_analysis_{phase}",
                    "current": current,
                    "total": total,
                }
            )
        ),
        cancel_callback=cancel_callback,
    )

    grouped_keys: set[str] = set()
    clusters: list[SetAnalysisCluster] = []

    for group in duplicate_scan.groups:
        member_paths = [group.keeper_path, *group.duplicate_paths]
        represented_sets = {
            membership_by_key.get(str(path))
            for path in member_paths
            if membership_by_key.get(str(path)) in {1, 2}
        }
        spans_both_sets = represented_sets == {1, 2}
        members: list[SetAnalysisMember] = []

        for index, path in enumerate(member_paths):
            grouped_keys.add(str(path))
            set_id = int(membership_by_key.get(str(path), 1))
            if index == 0:
                classification = "best" if spans_both_sets else "exclusive"
            else:
                classification = "duplicate"
            members.append(
                SetAnalysisMember(
                    path=path,
                    set_id=set_id,
                    classification=classification,
                    cluster_reason=group.reason,
                    confidence=group.confidence,
                )
            )

        clusters.append(
            SetAnalysisCluster(
                members=tuple(members),
                survivor_path=group.keeper_path,
                spans_both_sets=spans_both_sets,
                reason=group.reason,
                survivor_reason=group.keeper_reason,
                confidence=group.confidence,
            )
        )

    for path in combined_paths:
        path_key = str(path)
        if path_key in grouped_keys:
            continue
        set_id = int(membership_by_key.get(path_key, 1))
        clusters.append(
            SetAnalysisCluster(
                members=(
                    SetAnalysisMember(
                        path=path,
                        set_id=set_id,
                        classification="exclusive",
                        cluster_reason="unmatched",
                        confidence=1.0,
                    ),
                ),
                survivor_path=path,
                spans_both_sets=False,
                reason="unmatched",
                survivor_reason=f"Only in Set {set_id}",
                confidence=1.0,
            )
        )

    clusters.sort(
        key=lambda cluster: (
            0 if cluster.spans_both_sets else 1,
            stable_path_sort_key(cluster.survivor_path),
        )
    )

    return SetAnalysisResult(
        set1_source_folders=tuple(normalized_set_1),
        set2_source_folders=tuple(normalized_set_2),
        scanned_set1_paths=tuple(collected_set_1),
        scanned_set2_paths=tuple(collected_set_2),
        clusters=tuple(clusters),
        duplicate_scan_truncated=duplicate_scan.truncated,
        truncated_by_file_limit=truncated_by_file_limit,
    )


def build_set_consolidation_plan(
    analysis_result: SetAnalysisResult,
    destination_folder: Path,
) -> ConsolidationPlan:
    """Build a flat-folder consolidation plan from a reviewed set-analysis result."""
    destination = Path(destination_folder)
    move_entries: list[ConsolidationPlanEntry] = []
    trash_paths: list[Path] = []
    assigned_target_keys: set[str] = set()
    conflict_count = 0

    survivor_members: list[SetAnalysisMember] = []
    for cluster in analysis_result.clusters:
        for member in cluster.members:
            if member.classification in {"best", "exclusive"}:
                survivor_members.append(member)
            elif member.classification == "duplicate":
                trash_paths.append(member.path)

    for member in survivor_members:
        target_path, renamed = _resolve_target_path(
            source_path=member.path,
            set_id=member.set_id,
            destination_folder=destination,
            assigned_target_keys=assigned_target_keys,
        )
        if renamed:
            conflict_count += 1
        move_entries.append(
            ConsolidationPlanEntry(
                source_path=member.path,
                target_path=target_path,
                set_id=member.set_id,
                classification=member.classification,
                target_name_changed=renamed,
            )
        )

    move_entries.sort(key=lambda entry: stable_path_sort_key(entry.source_path))
    trash_paths = sorted(set(trash_paths), key=stable_path_sort_key)
    return ConsolidationPlan(
        destination_folder=destination,
        move_entries=tuple(move_entries),
        trash_paths=tuple(trash_paths),
        conflict_count=conflict_count,
    )


def _resolve_target_path(
    *,
    source_path: Path,
    set_id: int,
    destination_folder: Path,
    assigned_target_keys: set[str],
) -> tuple[Path, bool]:
    destination = Path(destination_folder)
    original_candidate = destination / source_path.name
    if _target_is_available(original_candidate, source_path, assigned_target_keys):
        assigned_target_keys.add(normalized_path_key(original_candidate))
        return original_candidate, False

    labeled_stem = f"{source_path.stem} [Set {set_id}]"
    labeled_candidate = destination / f"{labeled_stem}{source_path.suffix}"
    if _target_is_available(labeled_candidate, source_path, assigned_target_keys):
        assigned_target_keys.add(normalized_path_key(labeled_candidate))
        return labeled_candidate, True

    counter = 2
    while True:
        numbered_candidate = destination / f"{labeled_stem} ({counter}){source_path.suffix}"
        if _target_is_available(numbered_candidate, source_path, assigned_target_keys):
            assigned_target_keys.add(normalized_path_key(numbered_candidate))
            return numbered_candidate, True
        counter += 1


def _target_is_available(candidate: Path, source_path: Path, assigned_target_keys: set[str]) -> bool:
    candidate_key = normalized_path_key(candidate)
    if candidate_key in assigned_target_keys:
        return False
    if candidate.exists() and not paths_match(candidate, source_path):
        return False
    return True