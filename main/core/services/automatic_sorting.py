"""Suggest visually coherent image groups without claiming a final narrative order."""

from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import heapq
import math
from operator import mul, sub
from pathlib import Path
import re
from typing import Callable, Sequence

from PIL import ExifTags, Image

from ..exceptions import OperationCancelledError
from ..models import AutomaticSortingOptions, AutomaticSortingResult, SuggestedImageGroup
from .image_preview import open_oriented_preview


RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
EXTRACTOR_VERSION = "visual-v4-capture-time"
GROUPING_THRESHOLDS = {
    "tight": 0.86,
    "balanced": 0.79,
    "broad": 0.72,
}
TONE_RESCUE_PROFILES = {
    "tight": (0.04, 0.95),
    "balanced": (0.065, 0.90),
    "broad": (0.075, 0.87),
}
MIN_RELIABLE_TONE_STRENGTH = 0.12
TONE_DISTANCE_SCALE = 30.0
MAX_NEIGHBORS = 10
PAIR_EVIDENCE_CACHE_MAX_ITEMS = 3_000
ORDERING_MAX_STARTS = 8
ORDERING_TWO_OPT_PASSES = 3
MIN_ORDERING_AVERAGE_GAIN = 0.015
MIN_DIRECTION_TIME_COVERAGE = 0.60
# Weights for histogram, spatial RGB, content profile, spatial luma, aspect, and edge
# similarity, in that order.
_VISUAL_WEIGHTS = (0.30, 0.20, 0.20, 0.15, 0.10, 0.05)

_EXIF_TAG_IDS: dict[str, int] = {}
for _tag_id, _tag_name in ExifTags.TAGS.items():
    _EXIF_TAG_IDS.setdefault(_tag_name, _tag_id)
_CAPTURE_TIME_TAG_IDS = tuple(
    _EXIF_TAG_IDS[name]
    for name in ("DateTimeOriginal", "DateTimeDigitized", "DateTime")
    if name in _EXIF_TAG_IDS
)
_GPS_INFO_TAG_ID = _EXIF_TAG_IDS.get("GPSInfo")
_EXIF_SUB_IFD_TAG_ID = _EXIF_TAG_IDS.get("ExifOffset")

# Pillow stores HSV channels as 0..255; every per-pixel test below depends on one channel
# value at a time, so it is evaluated once per possible value instead of once per pixel.
_UNIT_CHANNEL_VALUES = tuple(raw / 255.0 for raw in range(256))
_HUE_BIN_BY_VALUE = tuple(min(11, int(unit * 12)) for unit in _UNIT_CHANNEL_VALUES)
_QUARTER_BIN_BY_VALUE = tuple(min(3, int(unit * 4)) for unit in _UNIT_CHANNEL_VALUES)
# Content-profile rules as (hue, saturation, value) predicates; None leaves a channel unconstrained.
_CONTENT_PROFILE_RULES: tuple[tuple[Callable[[float], bool] | None, ...], ...] = (
    (None, None, lambda v: v < 0.22),  # dark
    (None, lambda s: s < 0.35, lambda v: v > 0.78),  # bright/neutral
    (None, lambda s: s < 0.16, None),  # neutral
    (lambda h: 0.50 <= h <= 0.70, lambda s: s > 0.18, None),  # blue/cyan
    (lambda h: 0.20 <= h <= 0.46, lambda s: s > 0.20, None),  # foliage/green
    (lambda h: h <= 0.12 or h >= 0.94, lambda s: s > 0.20, None),  # warm/red
    (
        lambda h: h <= 0.10 or h >= 0.96,
        lambda s: 0.15 <= s <= 0.70,
        lambda v: v >= 0.28,
    ),  # skin-like warm tones
    (lambda h: 0.50 <= h <= 0.68, None, lambda v: v > 0.58),  # bright sky-like blue
)


def _content_profile_mask_table(channel: int) -> bytes:
    """Map each channel value to a bitmask of the profile rules it does not rule out."""
    return bytes(
        sum(
            1 << bit
            for bit, rule in enumerate(_CONTENT_PROFILE_RULES)
            if rule[channel] is None or rule[channel](unit)
        )
        for unit in _UNIT_CHANNEL_VALUES
    )


_CONTENT_PROFILE_MASKS = tuple(_content_profile_mask_table(channel) for channel in range(3))


@dataclass(frozen=True)
class ImageGroupingFeatures:
    path: Path
    color_histogram: tuple[float, ...]
    spatial_rgb: tuple[float, ...]
    spatial_luma: tuple[float, ...]
    content_profile: tuple[float, ...]
    edge_density: float
    aspect_ratio: float
    tone_chroma: tuple[float, float] = (128.0, 128.0)
    tone_strength: float = 0.0
    captured_at: float | None = None
    gps: tuple[float, float] | None = None
    filename_family: str = ""


def suggest_image_groups(
    paths: Sequence[Path],
    options: AutomaticSortingOptions | None = None,
    *,
    feature_provider: Callable[[Path], ImageGroupingFeatures] | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> AutomaticSortingResult:
    """Analyze *paths* and return conservative, deterministic suggested groups."""
    normalized_options = options or AutomaticSortingOptions()
    strength = str(normalized_options.grouping_strength or "balanced").lower()
    threshold = GROUPING_THRESHOLDS.get(strength, GROUPING_THRESHOLDS["balanced"])
    tone_rescue_margin, tone_rescue_threshold = TONE_RESCUE_PROFILES.get(
        strength,
        TONE_RESCUE_PROFILES["balanced"],
    )
    extractor = feature_provider or extract_image_grouping_features
    normalized_paths = _unique_existing_paths(paths)

    features: list[ImageGroupingFeatures] = []
    skipped: list[Path] = []
    total = len(normalized_paths)
    for index, path in enumerate(normalized_paths, start=1):
        _raise_if_cancelled(cancel_callback)
        try:
            features.append(extractor(path))
        except Exception:
            # A broken image must not discard useful suggestions for the rest of the tray.
            skipped.append(path)
        if progress_callback is not None:
            progress_callback("automatic_sorting_features", index, max(1, total))

    if len(features) < 2:
        uncertain = tuple(feature.path for feature in features)
        return AutomaticSortingResult((), uncertain, tuple(skipped), len(features))

    if progress_callback is not None:
        progress_callback("automatic_sorting_comparisons", 0, len(features))
    pair_scores = _PairScores(features, use_capture_context=normalized_options.use_capture_context)
    groups_by_index = _cluster_features(
        features,
        threshold=threshold,
        tone_rescue_margin=tone_rescue_margin,
        tone_rescue_threshold=tone_rescue_threshold,
        use_capture_context=normalized_options.use_capture_context,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
        pair_scores=pair_scores,
    )

    grouped_indices = {index for group in groups_by_index for index in group}
    uncertain_paths = tuple(
        feature.path for index, feature in enumerate(features) if index not in grouped_indices
    )
    suggested_groups_list: list[SuggestedImageGroup] = []
    for group in groups_by_index:
        ordered_group = _order_group_indices(
            group,
            features,
            use_capture_context=normalized_options.use_capture_context,
            cancel_callback=cancel_callback,
            pair_scores=pair_scores,
        )
        suggested_groups_list.append(
            _build_suggested_group(
                ordered_group,
                features,
                normalized_options.use_capture_context,
                visually_ordered=ordered_group != group,
                pair_scores=pair_scores,
            )
        )
    suggested_groups = tuple(suggested_groups_list)
    if progress_callback is not None:
        progress_callback("automatic_sorting_finalizing", len(features), len(features))
    return AutomaticSortingResult(
        groups=suggested_groups,
        uncertain_paths=uncertain_paths,
        skipped_paths=tuple(skipped),
        analyzed_count=len(features),
    )


def extract_image_grouping_features(path: Path) -> ImageGroupingFeatures:
    """Extract a compact Pillow-only visual and capture-context descriptor."""
    with Image.open(path) as source:
        exif = source.getexif()
        preview, (width, height) = open_oriented_preview(source)
        image = preview.convert("RGB")
        aspect_ratio = width / max(1, height)
        sample = image.resize((48, 48), RESAMPLE_BILINEAR)
        spatial = sample.resize((3, 3), RESAMPLE_BILINEAR)
        spatial_rgb = tuple(channel / 255.0 for channel in spatial.tobytes())
        sample_luma = sample.convert("L")
        spatial_luma_image = sample_luma.resize((4, 4), RESAMPLE_BILINEAR)
        spatial_luma = tuple(value / 255.0 for value in spatial_luma_image.tobytes())
        sample_hsv = sample.convert("HSV")
        color_histogram, content_profile = _color_descriptors(sample_hsv)
        tone_chroma, tone_strength = _overall_tone_descriptor(sample, sample_hsv)
        edge_density = _edge_density(sample_luma.resize((16, 16), RESAMPLE_BILINEAR))
        captured_at = _capture_timestamp(exif)
        gps = _gps_coordinates(exif)

    return ImageGroupingFeatures(
        path=path,
        color_histogram=color_histogram,
        spatial_rgb=spatial_rgb,
        spatial_luma=spatial_luma,
        content_profile=content_profile,
        edge_density=edge_density,
        aspect_ratio=aspect_ratio,
        tone_chroma=tone_chroma,
        tone_strength=tone_strength,
        captured_at=captured_at,
        gps=gps,
        filename_family=_filename_family(path),
    )


def grouping_similarity(
    left: ImageGroupingFeatures,
    right: ImageGroupingFeatures,
    *,
    use_capture_context: bool = True,
) -> float:
    """Return a normalized group-affinity score for two different images."""
    weights = list(_VISUAL_WEIGHTS)
    histogram_similarity = _histogram_intersection(left.color_histogram, right.color_histogram)
    spatial_similarity = _mean_absolute_similarity(left.spatial_rgb, right.spatial_rgb)
    luma_similarity = _mean_absolute_similarity(left.spatial_luma, right.spatial_luma)
    content_similarity = _mean_absolute_similarity(left.content_profile, right.content_profile)
    aspect_similarity = 1.0 - min(
        1.0,
        abs(math.log(max(0.05, left.aspect_ratio)) - math.log(max(0.05, right.aspect_ratio))) / 1.5,
    )
    edge_similarity = 1.0 - min(1.0, abs(left.edge_density - right.edge_density) * 2.0)
    values = [
        histogram_similarity,
        spatial_similarity,
        content_similarity,
        luma_similarity,
        aspect_similarity,
        edge_similarity,
    ]

    if use_capture_context:
        if left.captured_at is not None and right.captured_at is not None:
            weights.append(0.10)
            values.append(_time_similarity(left.captured_at, right.captured_at))
        if left.gps is not None and right.gps is not None:
            weights.append(0.04)
            values.append(_location_similarity(left.gps, right.gps))
        if left.filename_family and right.filename_family:
            weights.append(0.025)
            values.append(1.0 if left.filename_family == right.filename_family else 0.0)

    total_weight = sum(weights)
    if total_weight <= 0.0:
        return 0.0
    return max(0.0, min(1.0, sum(map(mul, weights, values)) / total_weight))


def overall_tone_similarity(
    left: ImageGroupingFeatures,
    right: ImageGroupingFeatures,
) -> float:
    """Compare chromatic tone independently of brightness and composition."""
    if min(left.tone_strength, right.tone_strength) < MIN_RELIABLE_TONE_STRENGTH:
        return 0.0

    cb_delta = left.tone_chroma[0] - right.tone_chroma[0]
    cr_delta = left.tone_chroma[1] - right.tone_chroma[1]
    chroma_distance = math.sqrt((cb_delta * cb_delta) + (cr_delta * cr_delta))
    chroma_similarity = math.exp(-((chroma_distance / TONE_DISTANCE_SCALE) ** 2))
    strength_similarity = math.exp(
        -(abs(left.tone_strength - right.tone_strength) / 0.35)
    )
    return max(0.0, min(1.0, (0.92 * chroma_similarity) + (0.08 * strength_similarity)))


class _PairScores:
    """Grouping and tone scores for pairs of one feature list.

    Scores are memoized in dense triangular arrays when the list is small enough, so the
    clustering, ordering, and summary stages compute each pair at most once.
    """

    def __init__(
        self,
        features: Sequence[ImageGroupingFeatures],
        *,
        use_capture_context: bool,
        memoize: bool = True,
    ) -> None:
        self.features = features
        self.use_capture_context = use_capture_context
        self.count = len(features)
        if memoize and self.count <= PAIR_EVIDENCE_CACHE_MAX_ITEMS:
            pair_count = (self.count * max(0, self.count - 1)) // 2
            self._scores: array | None = array("d", [math.nan]) * pair_count
            self._tone_scores: array | None = array("d", [math.nan]) * pair_count
        else:
            self._scores = None
            self._tone_scores = None

    def score(self, left_index: int, right_index: int) -> float:
        scores = self._scores
        if scores is None:
            return self._compute_score(left_index, right_index)
        offset = _pair_offset(self.count, left_index, right_index)
        value = scores[offset]
        if value != value:  # NaN marks a pair that has not been computed yet.
            value = self._compute_score(left_index, right_index)
            scores[offset] = value
        return value

    def tone(self, left_index: int, right_index: int) -> float:
        tone_scores = self._tone_scores
        if tone_scores is None:
            return overall_tone_similarity(self.features[left_index], self.features[right_index])
        offset = _pair_offset(self.count, left_index, right_index)
        value = tone_scores[offset]
        if value != value:
            value = overall_tone_similarity(self.features[left_index], self.features[right_index])
            tone_scores[offset] = value
        return value

    def _compute_score(self, left_index: int, right_index: int) -> float:
        return grouping_similarity(
            self.features[left_index],
            self.features[right_index],
            use_capture_context=self.use_capture_context,
        )


def _cluster_features(
    features: Sequence[ImageGroupingFeatures],
    *,
    threshold: float,
    tone_rescue_margin: float,
    tone_rescue_threshold: float,
    use_capture_context: bool,
    progress_callback: Callable[[str, int, int], None] | None,
    cancel_callback: Callable[[], bool] | None,
    pair_scores: _PairScores | None = None,
) -> list[list[int]]:
    count = len(features)
    if pair_scores is None:
        pair_scores = _PairScores(features, use_capture_context=use_capture_context)
    score_for_pair = pair_scores.score
    tone_score_for_pair = pair_scores.tone
    neighbor_heaps: list[list[tuple[float, int]]] = [[] for _ in range(count)]
    tone_neighbor_heaps: list[list[tuple[float, int]]] = [[] for _ in range(count)]
    tone_band_floor = threshold - tone_rescue_margin

    for left_index in range(count):
        _raise_if_cancelled(cancel_callback)
        for right_index in range(left_index + 1, count):
            score = score_for_pair(left_index, right_index)
            # Only pairs at or above the threshold can become mutual edges. Lower scores rank
            # below every such pair, so leaving them out of the heaps never changes which
            # qualifying neighbors a heap retains.
            if score >= threshold:
                _push_neighbor(neighbor_heaps[left_index], score, right_index)
                _push_neighbor(neighbor_heaps[right_index], score, left_index)
            elif score >= tone_band_floor:
                tone_score = tone_score_for_pair(left_index, right_index)
                if tone_score >= tone_rescue_threshold:
                    _push_neighbor(tone_neighbor_heaps[left_index], tone_score, right_index)
                    _push_neighbor(tone_neighbor_heaps[right_index], tone_score, left_index)
        if progress_callback is not None:
            progress_callback("automatic_sorting_comparisons", left_index + 1, count)

    neighbor_maps = [
        {neighbor_index: score for score, neighbor_index in heap}
        for heap in neighbor_heaps
    ]
    mutual_edges: list[tuple[float, int, int]] = []
    for left_index, neighbors in enumerate(neighbor_maps):
        for right_index, score in neighbors.items():
            if right_index <= left_index or score < threshold:
                continue
            reverse_score = neighbor_maps[right_index].get(left_index)
            if reverse_score is not None and reverse_score >= threshold:
                mutual_edges.append((min(score, reverse_score), left_index, right_index))

    mutual_edges.sort(key=lambda edge: (-edge[0], edge[1], edge[2]))
    clusters: list[set[int]] = [{index} for index in range(count)]
    membership = list(range(count))
    for edge_score, left_index, right_index in mutual_edges:
        _raise_if_cancelled(cancel_callback)
        left_cluster_index = membership[left_index]
        right_cluster_index = membership[right_index]
        if left_cluster_index == right_cluster_index:
            continue
        left_cluster = clusters[left_cluster_index]
        right_cluster = clusters[right_cluster_index]
        if not left_cluster or not right_cluster:
            continue
        cross_scores = [
            score_for_pair(a, b)
            for a in left_cluster
            for b in right_cluster
        ]
        average_cross_score = sum(cross_scores) / max(1, len(cross_scores))
        # Requiring centroid-like cohesion prevents one plausible bridge from joining two themes.
        if average_cross_score < threshold or min(cross_scores) < (threshold - 0.08):
            continue
        left_cluster.update(right_cluster)
        right_cluster.clear()
        for member_index in left_cluster:
            membership[member_index] = left_cluster_index

    # Tone rescue is deliberately a second pass: normal relationships establish the same
    # clusters as before, then exceptional chroma agreement may join near-threshold groups.
    tone_neighbor_maps = [
        {neighbor_index: score for score, neighbor_index in heap}
        for heap in tone_neighbor_heaps
    ]
    mutual_tone_edges: list[tuple[float, int, int]] = []
    for left_index, neighbors in enumerate(tone_neighbor_maps):
        for right_index, tone_score in neighbors.items():
            if right_index <= left_index:
                continue
            reverse_score = tone_neighbor_maps[right_index].get(left_index)
            if reverse_score is not None:
                mutual_tone_edges.append(
                    (min(tone_score, reverse_score), left_index, right_index)
                )

    mutual_tone_edges.sort(key=lambda edge: (-edge[0], edge[1], edge[2]))
    for _tone_score, left_index, right_index in mutual_tone_edges:
        _raise_if_cancelled(cancel_callback)
        left_cluster_index = membership[left_index]
        right_cluster_index = membership[right_index]
        if left_cluster_index == right_cluster_index:
            continue
        left_cluster = clusters[left_cluster_index]
        right_cluster = clusters[right_cluster_index]
        if not left_cluster or not right_cluster:
            continue

        cross_pairs = [(a, b) for a in left_cluster for b in right_cluster]
        cross_scores = [
            score_for_pair(a, b)
            for a, b in cross_pairs
        ]
        cross_tone_scores = [
            tone_score_for_pair(a, b)
            for a, b in cross_pairs
        ]
        average_cross_score = sum(cross_scores) / max(1, len(cross_scores))
        average_tone_score = sum(cross_tone_scores) / max(1, len(cross_tone_scores))
        if average_cross_score < (threshold - tone_rescue_margin):
            continue
        if min(cross_scores) < (threshold - tone_rescue_margin - 0.06):
            continue
        if average_tone_score < tone_rescue_threshold:
            continue
        if min(cross_tone_scores) < (tone_rescue_threshold - 0.08):
            continue

        left_cluster.update(right_cluster)
        right_cluster.clear()
        for member_index in left_cluster:
            membership[member_index] = left_cluster_index

    output = [sorted(cluster) for cluster in clusters if len(cluster) >= 2]
    output.sort(key=lambda group: group[0])
    return output


def _build_suggested_group(
    indices: list[int],
    features: Sequence[ImageGroupingFeatures],
    use_capture_context: bool,
    *,
    visually_ordered: bool = False,
    pair_scores: _PairScores | None = None,
) -> SuggestedImageGroup:
    if pair_scores is None:
        pair_scores = _PairScores(features, use_capture_context=use_capture_context, memoize=False)
    group_pairs = [
        (left, right)
        for offset, left in enumerate(indices)
        for right in indices[offset + 1 :]
    ]
    group_scores = [pair_scores.score(left, right) for left, right in group_pairs]
    confidence = sum(group_scores) / max(1, len(group_scores))
    reasons = ["similar appearance, palette, and composition"]
    tone_scores = [pair_scores.tone(left, right) for left, right in group_pairs]
    if tone_scores and (sum(tone_scores) / len(tone_scores)) >= 0.90:
        reasons.append("strong shared overall tone")
    if visually_ordered:
        reasons.append("arranged for visual continuity")
    timestamps = [features[index].captured_at for index in indices]
    known_timestamps = [value for value in timestamps if value is not None]
    if len(known_timestamps) >= 2 and max(known_timestamps) - min(known_timestamps) <= 3600:
        reasons.append("captured within one hour")
    families = {features[index].filename_family for index in indices if features[index].filename_family}
    if len(families) == 1 and families:
        reasons.append("same filename run")
    return SuggestedImageGroup(
        paths=tuple(features[index].path for index in indices),
        confidence=confidence,
        reasons=tuple(reasons),
    )


def _order_group_indices(
    indices: list[int],
    features: Sequence[ImageGroupingFeatures],
    *,
    use_capture_context: bool,
    cancel_callback: Callable[[], bool] | None = None,
    pair_scores: _PairScores | None = None,
) -> list[int]:
    """Order a fixed group to maximize adjacent similarity without changing membership."""
    if len(indices) <= 2:
        return list(indices)

    if pair_scores is None:
        pair_scores = _PairScores(features, use_capture_context=use_capture_context, memoize=False)
    item_count = len(indices)
    similarities = [array("d", [0.0]) * item_count for _ in range(item_count)]
    for left_position in range(item_count):
        _raise_if_cancelled(cancel_callback)
        similarities[left_position][left_position] = 1.0
        for right_position in range(left_position + 1, item_count):
            score = pair_scores.score(indices[left_position], indices[right_position])
            similarities[left_position][right_position] = score
            similarities[right_position][left_position] = score

    baseline = list(range(item_count))
    baseline_score = _path_similarity_score(baseline, similarities)
    mean_similarities = [
        sum(similarities[position][other] for other in range(item_count) if other != position)
        / max(1, item_count - 1)
        for position in range(item_count)
    ]
    peripheral_positions = sorted(
        range(item_count),
        key=lambda position: (mean_similarities[position], indices[position]),
    )[:ORDERING_MAX_STARTS]
    start_positions = list(dict.fromkeys([baseline[0], baseline[-1], *peripheral_positions]))

    greedy_candidates: list[tuple[float, list[int]]] = [(baseline_score, baseline)]
    for start_position in start_positions:
        _raise_if_cancelled(cancel_callback)
        path = _greedy_similarity_path(
            start_position,
            similarities,
            indices,
            cancel_callback=cancel_callback,
        )
        greedy_candidates.append((_path_similarity_score(path, similarities), path))

    greedy_candidates.sort(key=lambda candidate: -candidate[0])
    best_path = baseline
    best_score = baseline_score
    for _, candidate_path in greedy_candidates[:3]:
        _raise_if_cancelled(cancel_callback)
        optimized_path = _two_opt_similarity_path(
            candidate_path,
            similarities,
            cancel_callback=cancel_callback,
        )
        optimized_score = _path_similarity_score(optimized_path, similarities)
        if optimized_score > best_score + 1e-12:
            best_path = optimized_path
            best_score = optimized_score

    average_gain = (best_score - baseline_score) / max(1, item_count - 1)
    if average_gain < MIN_ORDERING_AVERAGE_GAIN:
        return list(indices)

    ordered_indices = [indices[position] for position in best_path]
    return _orient_group_path(
        ordered_indices,
        features,
        use_capture_context=use_capture_context,
    )


def _greedy_similarity_path(
    start_position: int,
    similarities: Sequence[Sequence[float]],
    discovery_indices: Sequence[int],
    *,
    cancel_callback: Callable[[], bool] | None = None,
) -> list[int]:
    path = [start_position]
    remaining = set(range(len(similarities)))
    remaining.discard(start_position)
    while remaining:
        _raise_if_cancelled(cancel_callback)
        current = path[-1]
        next_position = max(
            remaining,
            key=lambda position: (
                similarities[current][position],
                -discovery_indices[position],
            ),
        )
        path.append(next_position)
        remaining.remove(next_position)
    return path


def _two_opt_similarity_path(
    path: list[int],
    similarities: Sequence[Sequence[float]],
    *,
    cancel_callback: Callable[[], bool] | None = None,
) -> list[int]:
    optimized = list(path)
    item_count = len(optimized)
    for _ in range(ORDERING_TWO_OPT_PASSES):
        _raise_if_cancelled(cancel_callback)
        improved = False
        for left in range(item_count - 1):
            if left % 32 == 0:
                _raise_if_cancelled(cancel_callback)
            for right in range(left + 1, item_count):
                before = 0.0
                after = 0.0
                if left > 0:
                    before += similarities[optimized[left - 1]][optimized[left]]
                    after += similarities[optimized[left - 1]][optimized[right]]
                if right + 1 < item_count:
                    before += similarities[optimized[right]][optimized[right + 1]]
                    after += similarities[optimized[left]][optimized[right + 1]]
                if after > before + 1e-12:
                    optimized[left : right + 1] = reversed(optimized[left : right + 1])
                    improved = True
        if not improved:
            break
    return optimized


def _path_similarity_score(
    path: Sequence[int],
    similarities: Sequence[Sequence[float]],
) -> float:
    return sum(
        similarities[left][right]
        for left, right in zip(path, path[1:])
    )


def _orient_group_path(
    ordered_indices: list[int],
    features: Sequence[ImageGroupingFeatures],
    *,
    use_capture_context: bool,
) -> list[int]:
    if use_capture_context:
        known_times = [
            (position, features[index].captured_at)
            for position, index in enumerate(ordered_indices)
            if features[index].captured_at is not None
        ]
        time_coverage = len(known_times) / max(1, len(ordered_indices))
        if len(known_times) >= 2 and time_coverage >= MIN_DIRECTION_TIME_COVERAGE:
            direction_score = 0
            for pair_index, (_, left_time) in enumerate(known_times):
                for _, right_time in known_times[pair_index + 1 :]:
                    if left_time == right_time:
                        continue
                    direction_score += 1 if right_time > left_time else -1
            if direction_score < 0:
                return list(reversed(ordered_indices))
            if direction_score > 0:
                return ordered_indices

    if ordered_indices[-1] < ordered_indices[0]:
        return list(reversed(ordered_indices))
    return ordered_indices


def _push_neighbor(heap: list[tuple[float, int]], score: float, index: int) -> None:
    entry = (score, index)
    if len(heap) < MAX_NEIGHBORS:
        heapq.heappush(heap, entry)
    elif entry > heap[0]:
        heapq.heapreplace(heap, entry)


def _pair_offset(item_count: int, left_index: int, right_index: int) -> int:
    if left_index == right_index:
        raise ValueError("Pair indices must differ")
    if left_index > right_index:
        left_index, right_index = right_index, left_index
    row_start = (left_index * ((2 * item_count) - left_index - 1)) // 2
    return row_start + (right_index - left_index - 1)


def _color_descriptors(hsv_image: Image.Image) -> tuple[tuple[float, ...], tuple[float, ...]]:
    hue_bins = [0.0] * 12
    saturation_bins = [0.0] * 4
    value_bins = [0.0] * 4
    channel_counts = hsv_image.histogram()
    for raw in range(256):
        hue_bins[_HUE_BIN_BY_VALUE[raw]] += channel_counts[raw]
        saturation_bins[_QUARTER_BIN_BY_VALUE[raw]] += channel_counts[256 + raw]
        value_bins[_QUARTER_BIN_BY_VALUE[raw]] += channel_counts[512 + raw]

    hue_bytes, saturation_bytes, value_bytes = (band.tobytes() for band in hsv_image.split())
    pixel_count = len(hue_bytes)
    total = max(1, pixel_count)
    hue_masks, saturation_masks, value_masks = _CONTENT_PROFILE_MASKS
    # A bytewise AND of the per-channel masks yields, per pixel, the rules it satisfies.
    satisfied_rules = (
        int.from_bytes(hue_bytes.translate(hue_masks), "little")
        & int.from_bytes(saturation_bytes.translate(saturation_masks), "little")
        & int.from_bytes(value_bytes.translate(value_masks), "little")
    ).to_bytes(pixel_count, "little")
    mask_counts = Counter(satisfied_rules)
    profile = [
        float(sum(count for mask, count in mask_counts.items() if mask & (1 << bit)))
        for bit in range(len(_CONTENT_PROFILE_RULES))
    ]

    histogram = tuple(value / total for value in [*hue_bins, *saturation_bins, *value_bins])
    return histogram, tuple(value / total for value in profile)


def _overall_tone_descriptor(
    image: Image.Image,
    hsv_image: Image.Image,
) -> tuple[tuple[float, float], float]:
    """Return saturation-weighted YCbCr chroma and confidence in that chroma."""
    _, cb_band, cr_band = image.convert("YCbCr").split()
    saturation_bytes = hsv_image.getchannel("S").tobytes()
    # Neutral highlights and shadows should not pull a colored scene toward gray, so each
    # pixel's chroma is weighted by its squared saturation. Sums stay in exact integers.
    weights = list(map(mul, saturation_bytes, saturation_bytes))
    total_weight = sum(weights)
    pixel_count = max(1, len(saturation_bytes))
    tone_strength = sum(saturation_bytes) / 255.0 / pixel_count
    if total_weight == 0:
        return (128.0, 128.0), 0.0
    weighted_cb = sum(map(mul, cb_band.tobytes(), weights))
    weighted_cr = sum(map(mul, cr_band.tobytes(), weights))
    return (
        (weighted_cb / total_weight, weighted_cr / total_weight),
        max(0.0, min(1.0, tone_strength)),
    )


def _edge_density(image: Image.Image) -> float:
    width, height = image.size
    pixels = image.tobytes()
    if width < 2 or height < 2:
        return 0.0
    total_difference = 0.0
    comparisons = 0
    for y in range(height):
        for x in range(width):
            index = (y * width) + x
            if x + 1 < width:
                total_difference += abs(pixels[index] - pixels[index + 1]) / 255.0
                comparisons += 1
            if y + 1 < height:
                total_difference += abs(pixels[index] - pixels[index + width]) / 255.0
                comparisons += 1
    return total_difference / max(1, comparisons)


def _capture_timestamp(exif) -> float | None:
    # Cameras write DateTimeOriginal and DateTimeDigitized to the Exif sub-IFD. IFD0 holds
    # DateTime, which editing software rewrites on save, so it is only the last fallback.
    exif_sub_ifd: dict = {}
    if _EXIF_SUB_IFD_TAG_ID is not None:
        try:
            exif_sub_ifd = exif.get_ifd(_EXIF_SUB_IFD_TAG_ID)
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            exif_sub_ifd = {}
    for tag_id in _CAPTURE_TIME_TAG_IDS:
        raw_value = exif_sub_ifd.get(tag_id) or exif.get(tag_id)
        if not raw_value:
            continue
        try:
            return datetime.strptime(str(raw_value), "%Y:%m:%d %H:%M:%S").timestamp()
        except (TypeError, ValueError, OSError):
            continue
    return None


def _gps_coordinates(exif) -> tuple[float, float] | None:
    gps_tag = _GPS_INFO_TAG_ID
    if gps_tag is None:
        return None
    try:
        raw_gps = exif.get_ifd(gps_tag)
    except (AttributeError, KeyError, TypeError, ValueError):
        raw_gps = exif.get(gps_tag)
    if not raw_gps:
        return None
    try:
        gps = {ExifTags.GPSTAGS.get(key, key): value for key, value in raw_gps.items()}
        latitude = _degrees_to_decimal(gps["GPSLatitude"])
        longitude = _degrees_to_decimal(gps["GPSLongitude"])
        if str(gps.get("GPSLatitudeRef", "N")).upper() == "S":
            latitude = -latitude
        if str(gps.get("GPSLongitudeRef", "E")).upper() == "W":
            longitude = -longitude
        return latitude, longitude
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _degrees_to_decimal(parts) -> float:
    degrees, minutes, seconds = (float(value) for value in parts)
    return degrees + (minutes / 60.0) + (seconds / 3600.0)


def _filename_family(path: Path) -> str:
    stem = path.stem.lower()
    stem = re.sub(r"(?:copy|edited|edit|final|exported?)$", "", stem).strip(" _-.")
    stem = re.sub(r"\d+", "#", stem)
    stem = re.sub(r"[\s_.-]+", " ", stem).strip()
    return stem if any(character.isalpha() for character in stem) else ""


def _histogram_intersection(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    return max(0.0, min(1.0, sum(map(min, left, right)) / 3.0))


def _mean_absolute_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    difference = sum(map(abs, map(sub, left, right))) / len(left)
    return max(0.0, min(1.0, 1.0 - difference))


def _time_similarity(left: float, right: float) -> float:
    delta = abs(left - right)
    if delta <= 10 * 60:
        return 1.0
    if delta <= 60 * 60:
        return 0.85
    if delta <= 6 * 60 * 60:
        return 0.60
    if delta <= 24 * 60 * 60:
        return 0.30
    return 0.0


def _location_similarity(left: tuple[float, float], right: tuple[float, float]) -> float:
    distance = _haversine_km(left, right)
    if distance <= 0.1:
        return 1.0
    if distance <= 1.0:
        return 0.85
    if distance <= 10.0:
        return 0.55
    if distance <= 100.0:
        return 0.20
    return 0.0


def _haversine_km(left: tuple[float, float], right: tuple[float, float]) -> float:
    left_lat, left_lon = (math.radians(value) for value in left)
    right_lat, right_lon = (math.radians(value) for value in right)
    delta_lat = right_lat - left_lat
    delta_lon = right_lon - left_lon
    value = (
        math.sin(delta_lat / 2.0) ** 2
        + math.cos(left_lat) * math.cos(right_lat) * math.sin(delta_lon / 2.0) ** 2
    )
    return 6371.0 * 2.0 * math.asin(min(1.0, math.sqrt(value)))


def _unique_existing_paths(paths: Sequence[Path]) -> list[Path]:
    output: list[Path] = []
    seen: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        key = str(path)
        if key in seen or not path.exists() or not path.is_file():
            continue
        seen.add(key)
        output.append(path)
    return output


def _raise_if_cancelled(cancel_callback: Callable[[], bool] | None) -> None:
    if cancel_callback is not None and cancel_callback():
        raise OperationCancelledError()
