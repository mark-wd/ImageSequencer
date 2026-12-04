"""Suggest visually coherent image groups and arrange each along its likeliest progression."""

from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import dataclass, replace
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
from .color_identity import IDENTITY_SAMPLE_SIZE, ColorIdentityScores, color_signature
from .face_identity import FaceDescription, describe_faces
from .image_preview import open_oriented_preview
from .people_recognition import (
    SAME_CAST_SIMILARITY,
    average_linkage,
    cast_similarity,
    recognize_people,
)
from .seriation import progression_cost, spectral_order
from .subject_analysis import (
    SUBJECT_SAMPLE_SIZE,
    SubjectObservation,
    analyze_group_subjects,
    palette_similarity,
)


RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
EXTRACTOR_VERSION = "visual-v7-color-identity"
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
# How far below the grouping threshold two groups joined end to end may score, both as
# whole groups on average and for the images next to the junction.
STITCH_SUPPORT_SLACK = 0.08
# How far the junction of two joined groups has to stand out from their average similarity.
MIN_STITCH_JUNCTION_GAP = 0.05
# How strongly similarity between two joined groups has to fall with distance from the
# junction, as a negative correlation.
MIN_STITCH_DECAY = 0.5
MIN_AXIS_MEMBERS = 4
# Share of the subject's positional variance that must lie along one line.
MIN_MOVEMENT_LINEARITY = 0.85
# Minimum spread of subject positions along that line, in frame units.
MIN_MOVEMENT_SPREAD = 0.06
# The same spread relative to the subject's own extent. A subject that shifts by less than
# this is changing pose or scale, not travelling.
MIN_MOVEMENT_TRAVEL = 0.75
# Minimum spread of the logarithm of subject size for an approach or retreat.
MIN_SCALE_SPREAD = 0.30
MIN_TONE_SPREAD_IN_BLOCK = 0.12
MIN_TONE_SPREAD_BETWEEN_BLOCKS = 0.08
# Skin-tone coverage is a share of the subject, so image by image it compares only between
# subjects framed alike. This is the largest ratio between their sizes.
MAX_TONE_SIZE_RATIO = 1.6
# Block detection compares every pair of palettes, so it is limited to moderate groups.
MAX_SUBJECT_COLOR_BLOCK_MEMBERS = 400
SUBJECT_COLOR_BLOCK_THRESHOLD = 0.80
# An image is ambiguous when a palette from another block comes this close to both the
# block threshold and its weakest match inside its own block. Blocks cut from a gradual
# palette change are ambiguous at every cut, unlike distinct outfits.
SUBJECT_COLOR_BLOCK_GAP = 0.05
MAX_AMBIGUOUS_BLOCK_SHARE = 0.15
MIN_SUBJECT_COLOR_BLOCK_COVERAGE = 0.60
CONTENT_TYPES = ("general", "people", "animation")
# Color-identity similarity at which pictures are taken to show the same subjects.
COLOR_IDENTITY_THRESHOLD = 0.40
# Smallest scene, or block of one, that is split by color identity.
MIN_COLOR_IDENTITY_SPLIT_MEMBERS = 8
# How many of the closest color matches among pictures of recognized people have to agree
# before a picture in which nobody was recognized is counted as showing the same people.
CAST_ADOPTION_MATCHES = 3
# Minimum fraction of frames with a usable face-based tone measurement.
MIN_FACE_TONE_SAMPLE_FRACTION = 0.5
# Apply the tone cue only when the readings still vary after trimming both tails.
MIN_GROUP_TONE_SPREAD = 0.25

REASON_VISUAL_CONTINUITY = "arranged for visual continuity"
REASON_SUBJECT_MOVEMENT = "ordered along the subject's movement"
REASON_TONE_PROGRESSION = "ordered by changes in the subject's palette"
REASON_SUBJECT_COLORS = "kept matching subject colors together"
REASON_JOINED_SEQUENCE = "joined into one continuous sequence"
REASON_COLOR_IDENTITY = "shares distinctive subject colors"
REASON_SAME_PEOPLE = "shows the same people"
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
    # SUBJECT_SAMPLE_SIZE square RGB thumbnail for the group-level subject analysis.
    subject_sample: bytes = b""
    # Share of the subject region per color bin, for recognizing recurring subjects.
    color_signature: tuple[float, ...] = ()


def suggest_image_groups(
    paths: Sequence[Path],
    options: AutomaticSortingOptions | None = None,
    *,
    feature_provider: Callable[[Path], ImageGroupingFeatures] | None = None,
    face_provider: Callable[[Path], Sequence[FaceDescription] | None] | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> AutomaticSortingResult:
    """Analyze *paths* and return conservative, deterministic suggested groups.

    *face_provider* describes the faces in an image, or returns None when it cannot read
    faces. It is only consulted for the people content type.
    """
    normalized_options = options or AutomaticSortingOptions()
    strength = str(normalized_options.grouping_strength or "balanced").lower()
    content_type = str(normalized_options.content_type or "general").lower()
    if content_type not in CONTENT_TYPES:
        content_type = "general"
    threshold = GROUPING_THRESHOLDS.get(strength, GROUPING_THRESHOLDS["balanced"])
    tone_rescue_margin, tone_rescue_threshold = TONE_RESCUE_PROFILES.get(
        strength,
        TONE_RESCUE_PROFILES["balanced"],
    )
    extractor = feature_provider or extract_image_grouping_features
    face_reader = face_provider or describe_faces
    normalized_paths = _unique_existing_paths(paths)

    features: list[ImageGroupingFeatures] = []
    faces: list[Sequence[FaceDescription]] = []
    skipped: list[Path] = []
    total = len(normalized_paths)
    for index, path in enumerate(normalized_paths, start=1):
        _raise_if_cancelled(cancel_callback)
        try:
            features.append(extractor(path))
        except Exception:
            # A broken image must not discard useful suggestions for the rest of the tray.
            skipped.append(path)
        else:
            described = None
            if content_type == "people":
                try:
                    described = face_reader(path)
                except Exception:
                    # An image whose faces cannot be read is still sorted by what else it shows.
                    described = None
            faces.append(described or ())
        if progress_callback is not None:
            progress_callback("automatic_sorting_features", index, max(1, total))

    if len(features) < 2:
        uncertain = tuple(feature.path for feature in features)
        return AutomaticSortingResult((), uncertain, tuple(skipped), len(features))

    if progress_callback is not None:
        progress_callback("automatic_sorting_comparisons", 0, len(features))
    # A photographer turns the camera freely while shooting one person, so orientation does
    # not separate scenes of people.
    pair_scores = _PairScores(
        features,
        use_capture_context=normalized_options.use_capture_context,
        compare_orientation=content_type != "people",
    )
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

    suggested_groups_list: list[SuggestedImageGroup] = []
    grouped_indices: set[int] = set()

    def suggest(ordered_group: list[int], ordering_reasons: Sequence[str]) -> None:
        grouped_indices.update(ordered_group)
        suggested_groups_list.append(
            _build_suggested_group(
                ordered_group,
                features,
                normalized_options.use_capture_context,
                ordering_reasons=ordering_reasons,
                pair_scores=pair_scores,
            )
        )

    if content_type == "people":
        # People stay put while the photographer moves on to the next of them, so their
        # scenes are split by who is in the picture instead of being chained into progressions.
        people = recognize_people(faces, checkpoint=lambda: _raise_if_cancelled(cancel_callback))
        face_tone_share = _face_tone_share_by_picture(faces)
        for runs, shared_reasons in _people_groups(
            [sorted(group) for group in groups_by_index],
            people,
            features,
            cancel_callback,
        ):
            ordered_runs: list[list[int]] = []
            ordering_reasons = list(shared_reasons)
            group_face_tone_share = _group_face_tone_share([index for run in runs for index in run], face_tone_share)
            for run in runs:
                # A portrait series can move between close-ups and wide shots while retaining its palette.
                run_scores: _PairScores | _ColorIdentityPairScores = pair_scores
                if len(run) >= 3:
                    run_scores = _ColorIdentityPairScores(run, features, pair_scores)
                ordered_run, run_reasons = _arrange_group(
                    run,
                    features,
                    use_capture_context=normalized_options.use_capture_context,
                    cancel_callback=cancel_callback,
                    pair_scores=run_scores,
                    face_tone_share=group_face_tone_share,
                )
                ordered_runs.append(ordered_run)
                ordering_reasons.extend(
                    reason for reason in run_reasons if reason not in ordering_reasons
                )
            runs_by_tone = None
            if group_face_tone_share:
                runs_by_tone = _runs_by_face_tone_share(ordered_runs, group_face_tone_share)
            if runs_by_tone is not None:
                ordered_runs = runs_by_tone
                if REASON_TONE_PROGRESSION not in ordering_reasons:
                    ordering_reasons.append(REASON_TONE_PROGRESSION)
            suggest([index for run in ordered_runs for index in run], ordering_reasons)
    else:
        visual_paths = [
            _order_group_indices(
                group,
                features,
                use_capture_context=normalized_options.use_capture_context,
                cancel_callback=cancel_callback,
                pair_scores=pair_scores,
            )
            for group in groups_by_index
        ]
        for visual_path, joined in _stitch_progressions(
            visual_paths,
            threshold,
            pair_scores,
            cancel_callback,
        ):
            if joined:
                visual_path = _orient_group_path(
                    visual_path,
                    features,
                    use_capture_context=normalized_options.use_capture_context,
                )
            ordered_group, arranged_reasons = _arrange_group(
                sorted(visual_path),
                features,
                use_capture_context=normalized_options.use_capture_context,
                cancel_callback=cancel_callback,
                pair_scores=pair_scores,
                visual_path=visual_path,
                use_subject_appearance=content_type != "animation",
            )
            suggest(
                ordered_group,
                (*arranged_reasons, REASON_JOINED_SEQUENCE) if joined else arranged_reasons,
            )

    uncertain_paths = tuple(
        feature.path for index, feature in enumerate(features) if index not in grouped_indices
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
        subject_sample = sample.resize(
            (SUBJECT_SAMPLE_SIZE, SUBJECT_SAMPLE_SIZE),
            RESAMPLE_BILINEAR,
        ).tobytes()
        signature = color_signature(
            image.resize((IDENTITY_SAMPLE_SIZE, IDENTITY_SAMPLE_SIZE), RESAMPLE_BILINEAR)
        )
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
        subject_sample=subject_sample,
        color_signature=signature,
    )


def grouping_similarity(
    left: ImageGroupingFeatures,
    right: ImageGroupingFeatures,
    *,
    use_capture_context: bool = True,
    compare_orientation: bool = True,
) -> float:
    """Return a normalized group-affinity score for two different images."""
    weights = list(_VISUAL_WEIGHTS)
    histogram_similarity = _histogram_intersection(left.color_histogram, right.color_histogram)
    spatial_similarity = _mean_absolute_similarity(left.spatial_rgb, right.spatial_rgb)
    luma_similarity = _mean_absolute_similarity(left.spatial_luma, right.spatial_luma)
    content_similarity = _mean_absolute_similarity(left.content_profile, right.content_profile)
    aspect_similarity = 1.0
    if compare_orientation:
        aspect_similarity -= min(
            1.0,
            abs(math.log(max(0.05, left.aspect_ratio)) - math.log(max(0.05, right.aspect_ratio)))
            / 1.5,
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
        compare_orientation: bool = True,
    ) -> None:
        self.features = features
        self.use_capture_context = use_capture_context
        self.compare_orientation = compare_orientation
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
            compare_orientation=self.compare_orientation,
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
    if pair_scores is None:
        pair_scores = _PairScores(features, use_capture_context=use_capture_context)
    return _cluster_by_pair_scores(
        len(features),
        pair_scores,
        threshold=threshold,
        tone_rescue_margin=tone_rescue_margin,
        tone_rescue_threshold=tone_rescue_threshold,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )


def _cluster_by_pair_scores(
    count: int,
    pair_scores,
    *,
    threshold: float,
    tone_rescue_margin: float,
    tone_rescue_threshold: float,
    progress_callback: Callable[[str, int, int], None] | None,
    cancel_callback: Callable[[], bool] | None,
) -> list[list[int]]:
    """Cluster items 0..count-1 using *pair_scores*' ``score`` and ``tone`` pair lookups."""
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
    ordering_reasons: Sequence[str] = (),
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
    reasons.extend(ordering_reasons)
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


def _stitch_progressions(
    paths: Sequence[list[int]],
    threshold: float,
    pair_scores: _PairScores,
    cancel_callback: Callable[[], bool] | None = None,
) -> list[tuple[list[int], bool]]:
    """Join groups whose visual paths continue into each other end to end.

    Clustering caps how different two members of one group may be, which cuts a long
    gradual progression into consecutive groups. Returns one path per resulting group and
    whether it was joined from several; a joined path runs through its groups' own paths
    in chain order.
    """
    links = [
        link
        for left in range(len(paths))
        for right in range(left + 1, len(paths))
        for link in _progression_links(left, right, paths, threshold, pair_scores, cancel_callback)
    ]

    # Each end joins at most one other end and no chain may close on itself, so the result
    # is a set of open chains.
    links.sort(key=lambda link: (-link[0], *link[1:]))
    chain_ids = list(range(len(paths)))
    joined_ends: dict[tuple[int, int], tuple[int, int]] = {}
    for _, left, left_end, right, right_end in links:
        if (left, left_end) in joined_ends or (right, right_end) in joined_ends:
            continue
        left_chain, right_chain = chain_ids[left], chain_ids[right]
        if left_chain == right_chain:
            continue
        joined_ends[(left, left_end)] = (right, right_end)
        joined_ends[(right, right_end)] = (left, left_end)
        chain_ids = [left_chain if chain == right_chain else chain for chain in chain_ids]

    stitched: list[tuple[list[int], bool]] = []
    walked: set[int] = set()
    for start in range(len(paths)):
        linked_ends = [end for end in (0, -1) if (start, end) in joined_ends]
        if not linked_ends:
            stitched.append((paths[start], False))
            continue
        if start in walked or len(linked_ends) == 2:
            continue  # Reached when its chain is walked from one of the chain's two ends.
        chain_path: list[int] = []
        group, entry_end, exit_end = start, None, linked_ends[0]
        while True:
            walked.add(group)
            # A group is read away from the end it was entered at, towards the end it
            # leaves by.
            reads_forward = entry_end == 0 if entry_end is not None else exit_end == -1
            chain_path.extend(paths[group] if reads_forward else reversed(paths[group]))
            if exit_end is None:
                break
            group, entry_end = joined_ends[(group, exit_end)]
            exit_end = next(
                (end for end in (0, -1) if end != entry_end and (group, end) in joined_ends),
                None,
            )
        stitched.append((chain_path, True))
    stitched.sort(key=lambda item: min(item[0]))
    return stitched


def _progression_links(
    left: int,
    right: int,
    paths: Sequence[list[int]],
    threshold: float,
    pair_scores: _PairScores,
    cancel_callback: Callable[[], bool] | None,
) -> list[tuple[float, int, int, int, int]]:
    """Return the ends at which two groups read as one progression, with junction scores.

    A progression that clustering cut in two leaves a recognizable trace: an end image of
    one group closely matches an end image of the other, the images next to that junction
    agree as well, and similarity between the groups falls steadily with distance from the
    junction. Lookalike groups also have a best-matching pair of ends, but it barely
    stands out from their average and nothing decays away from it.
    """
    score = pair_scores.score
    support_floor = threshold - STITCH_SUPPORT_SLACK
    left_path, right_path = paths[left], paths[right]
    links: list[tuple[float, int, int, int, int]] = []
    average: float | None = None
    for left_end in (0, -1):
        for right_end in (0, -1):
            junction = score(left_path[left_end], right_path[right_end])
            if junction < threshold:
                continue
            left_inner = left_path[1 if left_end == 0 else -2]
            right_inner = right_path[1 if right_end == 0 else -2]
            support = (
                score(left_path[left_end], right_inner)
                + score(left_inner, right_path[right_end])
                + score(left_inner, right_inner)
            ) / 3.0
            if support < support_floor:
                continue

            _raise_if_cancelled(cancel_callback)
            from_left_junction = left_path if left_end == 0 else left_path[::-1]
            from_right_junction = right_path if right_end == 0 else right_path[::-1]
            distances: list[int] = []
            cross_scores: list[float] = []
            for left_distance, left_image in enumerate(from_left_junction):
                for right_distance, right_image in enumerate(from_right_junction):
                    distances.append(left_distance + right_distance)
                    cross_scores.append(score(left_image, right_image))
            if average is None:
                average = sum(cross_scores) / len(cross_scores)
            if average < support_floor:
                return []
            if (
                junction - average >= MIN_STITCH_JUNCTION_GAP
                and _correlation(distances, cross_scores) <= -MIN_STITCH_DECAY
            ):
                links.append((junction, left, left_end, right, right_end))
    return links


def _correlation(left: Sequence[float], right: Sequence[float]) -> float:
    count = len(left)
    left_mean = sum(left) / count
    right_mean = sum(right) / count
    left_spread = sum((value - left_mean) ** 2 for value in left)
    right_spread = sum((value - right_mean) ** 2 for value in right)
    if left_spread <= 0.0 or right_spread <= 0.0:
        return 0.0
    covariance = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right)
    )
    return covariance / math.sqrt(left_spread * right_spread)


def _arrange_group(
    indices: list[int],
    features: Sequence[ImageGroupingFeatures],
    *,
    use_capture_context: bool,
    cancel_callback: Callable[[], bool] | None = None,
    pair_scores: _PairScores | None = None,
    visual_path: list[int] | None = None,
    use_subject_appearance: bool = True,
    face_tone_share: dict[int, float] | None = None,
) -> tuple[list[int], tuple[str, ...]]:
    """Order a fixed group and report why, without changing its membership.

    Frames with similar subject palettes form blocks. Within each block, prefer a clear movement axis, then a change in tone share, then visual continuity.

    Supply *indices* in discovery order. Pass *visual_path* to reuse a previously computed path.
    With *use_subject_appearance* disabled, only movement and visual continuity guide the order.
    Face-based readings override the group estimate, including for frames with a missing reading.
    """
    if pair_scores is None:
        pair_scores = _PairScores(features, use_capture_context=use_capture_context, memoize=False)

    def visual_path_of(block: list[int]) -> list[int]:
        return _order_group_indices(
            block,
            features,
            use_capture_context=use_capture_context,
            cancel_callback=cancel_callback,
            pair_scores=pair_scores,
        )

    def order_block(block: list[int], block_path: list[int]) -> tuple[list[int], str | None]:
        return _order_block(
            block,
            block_path,
            subjects,
            features,
            use_capture_context=use_capture_context,
            use_tone_share=use_subject_appearance,
            face_tone_share=face_tone_share,
            pair_scores=pair_scores,
        )

    if visual_path is None:
        visual_path = visual_path_of(indices)
    subjects = _observe_subjects(indices, features, cancel_callback)
    if face_tone_share is not None:
        subjects = {
            index: replace(
                subjects.get(index, SubjectObservation()),
                tone_share=face_tone_share.get(index),
            )
            for index in indices
        }
    blocks = [indices]
    if use_subject_appearance:
        blocks = _subject_color_blocks(indices, subjects, cancel_callback)
    if len(blocks) == 1:
        ordered, reason = order_block(indices, visual_path)
        return ordered, ((reason,) if reason else ())

    reasons = [REASON_SUBJECT_COLORS]
    ordered_blocks: list[list[int]] = []
    for block in blocks:
        ordered, reason = order_block(block, visual_path_of(block))
        ordered_blocks.append(ordered)
        if reason and reason not in reasons:
            reasons.append(reason)
    arranged_blocks, by_tone_share = _order_blocks(
        ordered_blocks,
        subjects,
        pair_scores,
        cancel_callback,
    )
    if by_tone_share and REASON_TONE_PROGRESSION not in reasons:
        reasons.append(REASON_TONE_PROGRESSION)
    return [index for block in arranged_blocks for index in block], tuple(reasons)


def _color_identity_blocks(
    indices: list[int],
    features: Sequence[ImageGroupingFeatures],
    cancel_callback: Callable[[], bool] | None,
) -> list[list[int]]:
    """Split a scene into runs of pictures that show the same subjects.

    Blocks come back with pictures that share subjects next to each other, so a picture of
    two people sits between the pictures of each. Returns the whole scene as one block when
    it does not separate.
    """
    whole_scene = [list(indices)]
    count = len(indices)
    signatures = [features[index].color_signature for index in indices]
    if (
        not MIN_COLOR_IDENTITY_SPLIT_MEMBERS <= count <= MAX_SUBJECT_COLOR_BLOCK_MEMBERS
        or not all(signatures)
    ):
        return whole_scene

    scores = ColorIdentityScores(signatures)
    blocks = _cluster_by_pair_scores(
        count,
        scores,
        threshold=COLOR_IDENTITY_THRESHOLD,
        tone_rescue_margin=0.0,
        tone_rescue_threshold=1.0,
        progress_callback=None,
        cancel_callback=cancel_callback,
    )
    clustered = {position for block in blocks for position in block}
    if len(blocks) < 2 or len(clustered) < MIN_SUBJECT_COLOR_BLOCK_COVERAGE * count:
        return whole_scene

    def block_match(position: int, block: Sequence[int]) -> float:
        return sum(scores.score(position, member) for member in block) / len(block)

    # A picture that matched no block firmly still belongs to the scene, so it joins the
    # block it resembles most.
    joined_blocks = [list(block) for block in blocks]
    for position in range(count):
        if position not in clustered:
            _raise_if_cancelled(cancel_callback)
            best = max(range(len(blocks)), key=lambda number: block_match(position, blocks[number]))
            joined_blocks[best].append(position)
    for block in joined_blocks:
        block.sort()
    joined_blocks.sort(key=lambda block: block[0])

    joined_blocks = _blocks_along_similarity(joined_blocks, scores.score, cancel_callback)
    # Colors that set one block apart from the others are common inside it, so each block
    # is compared again among its own pictures and may separate further.
    return [
        sub_block
        for block in joined_blocks
        for sub_block in _color_identity_blocks(
            [indices[position] for position in block],
            features,
            cancel_callback,
        )
    ]


def _blocks_along_similarity(
    blocks: list[list[int]],
    score: Callable[[int, int], float],
    cancel_callback: Callable[[], bool] | None,
) -> list[list[int]]:
    """Order *blocks* so that those whose members match each other best sit side by side.

    Each block must be sorted and *blocks* in order of their first member, which ranks them
    in discovery order.
    """
    block_count = len(blocks)
    if block_count < 2:
        return blocks
    similarities = [array("d", [1.0]) * block_count for _ in range(block_count)]
    for left in range(block_count):
        _raise_if_cancelled(cancel_callback)
        for right in range(left + 1, block_count):
            similarities[left][right] = similarities[right][left] = sum(
                score(member, other) for member in blocks[left] for other in blocks[right]
            ) / (len(blocks[left]) * len(blocks[right]))
    first_seen = [block[0] for block in blocks]
    path = _visual_path_positions(similarities, first_seen, cancel_callback)
    if path is None:
        return blocks
    if _reads_backwards([first_seen[position] for position in path]):
        path.reverse()
    return [blocks[position] for position in path]


def _people_groups(
    scenes: Sequence[list[int]],
    people: Sequence[frozenset[int]],
    features: Sequence[ImageGroupingFeatures],
    cancel_callback: Callable[[], bool] | None,
) -> list[tuple[list[list[int]], tuple[str, ...]]]:
    """Plan the groups of a shoot of people, each as runs to arrange one after another.

    Group recurring subjects across locations, then split by palette. Group the remaining frames by color within each scene.
    """
    cast_blocks = _cast_blocks(people, cancel_callback)
    block_of = {index: number for number, block in enumerate(cast_blocks) for index in block}
    leftovers: list[list[int]] = []
    for scene in scenes:
        adopted = _adopt_into_casts(scene, block_of, features, cancel_callback)
        for index, number in adopted.items():
            cast_blocks[number].append(index)
        leftovers.append(
            [index for index in scene if index not in block_of and index not in adopted]
        )

    plans: list[tuple[list[list[int]], tuple[str, ...]]] = []
    for block in cast_blocks:
        runs = _color_identity_blocks(sorted(block), features, cancel_callback)
        if len(runs) > 1:
            plans.append((runs, (REASON_SAME_PEOPLE, REASON_SUBJECT_COLORS)))
        else:
            plans.append((runs, (REASON_SAME_PEOPLE,)))
    for leftover in leftovers:
        if len(leftover) < 2:
            continue
        parts = _color_identity_blocks(leftover, features, cancel_callback)
        for part in parts:
            plans.append(([part], (REASON_COLOR_IDENTITY,) if len(parts) > 1 else ()))
    return plans


def _cast_blocks(
    people: Sequence[frozenset[int]],
    cancel_callback: Callable[[], bool] | None,
) -> list[list[int]]:
    """Group the pictures of recognized people by who is in them.

    Blocks that share people sit next to each other, so the pictures of two people together
    come between the pictures of each alone. Pictures whose combination of people shows only
    once form one last block; a single such picture is left out.
    """
    pictures_by_cast: dict[frozenset[int], list[int]] = {}
    for index, cast in enumerate(people):
        if cast:
            pictures_by_cast.setdefault(cast, []).append(index)
    casts = list(pictures_by_cast)

    def score(left: int, right: int) -> float:
        return cast_similarity(casts[left], casts[right])

    def pictures_of(cast_numbers: Sequence[int]) -> list[int]:
        return sorted(
            index for number in cast_numbers for index in pictures_by_cast[casts[number]]
        )

    clusters = average_linkage(
        len(casts),
        score,
        SAME_CAST_SIMILARITY,
        weights=[len(pictures_by_cast[cast]) for cast in casts],
        checkpoint=lambda: _raise_if_cancelled(cancel_callback),
    )
    recurring: list[list[int]] = []
    one_offs: list[int] = []
    for cluster in clusters:
        if len(pictures_of(cluster)) >= 2:
            recurring.append(cluster)
        else:
            one_offs.extend(cluster)
    blocks = [
        pictures_of(cluster)
        for cluster in _blocks_along_similarity(recurring, score, cancel_callback)
    ]
    if len(one_offs) >= 2:
        blocks.append(pictures_of(one_offs))
    return blocks


def _adopt_into_casts(
    scene: Sequence[int],
    block_of: dict[int, int],
    features: Sequence[ImageGroupingFeatures],
    cancel_callback: Callable[[], bool] | None,
) -> dict[int, int]:
    """Find the cast block of scene pictures in which nobody was recognized, by color.

    A picture is adopted when the recognized pictures of its scene that match it best all
    belong to one block and all match it as pictures of the same subjects do.
    """
    members = sorted(scene)
    recognized = [position for position, index in enumerate(members) if index in block_of]
    signatures = [features[index].color_signature for index in members]
    if (
        len(recognized) < CAST_ADOPTION_MATCHES
        or len(members) > MAX_SUBJECT_COLOR_BLOCK_MEMBERS
        or not all(signatures)
    ):
        return {}

    scores = ColorIdentityScores(signatures)
    adopted: dict[int, int] = {}
    for position, index in enumerate(members):
        if index in block_of:
            continue
        _raise_if_cancelled(cancel_callback)
        closest = heapq.nlargest(
            CAST_ADOPTION_MATCHES,
            recognized,
            key=lambda other: (scores.score(position, other), -other),
        )
        blocks = {block_of[members[other]] for other in closest}
        if len(blocks) == 1 and scores.score(position, closest[-1]) >= COLOR_IDENTITY_THRESHOLD:
            adopted[index] = blocks.pop()
    return adopted


class _ColorIdentityPairScores:
    """Color-identity scores among one group, addressed by feature index like _PairScores."""

    def __init__(
        self,
        indices: Sequence[int],
        features: Sequence[ImageGroupingFeatures],
        pair_scores: _PairScores,
    ) -> None:
        self._pair_scores = pair_scores
        self._positions = {index: position for position, index in enumerate(indices)}
        self._identity = ColorIdentityScores([features[index].color_signature for index in indices])

    def score(self, left_index: int, right_index: int) -> float:
        return self._identity.score(self._positions[left_index], self._positions[right_index])

    def tone(self, left_index: int, right_index: int) -> float:
        return self._pair_scores.tone(left_index, right_index)


def _observe_subjects(
    indices: Sequence[int],
    features: Sequence[ImageGroupingFeatures],
    cancel_callback: Callable[[], bool] | None,
) -> dict[int, SubjectObservation]:
    observations = analyze_group_subjects(
        [features[index].subject_sample for index in indices],
        checkpoint=lambda: _raise_if_cancelled(cancel_callback),
    )
    if observations is None:
        return {}
    return dict(zip(indices, observations))


class _PaletteScores:
    """Pair lookups over subject palettes, in the shape the clustering routine consumes."""

    def __init__(self, palettes: Sequence[Sequence[float]]) -> None:
        self._palettes = palettes
        self._scores: dict[tuple[int, int], float] = {}

    def score(self, left_index: int, right_index: int) -> float:
        key = (left_index, right_index) if left_index < right_index else (right_index, left_index)
        value = self._scores.get(key)
        if value is None:
            value = palette_similarity(self._palettes[key[0]], self._palettes[key[1]])
            self._scores[key] = value
        return value

    def tone(self, left_index: int, right_index: int) -> float:
        return 0.0


def _subject_color_blocks(
    indices: list[int],
    subjects: dict[int, SubjectObservation],
    cancel_callback: Callable[[], bool] | None,
) -> list[list[int]]:
    """Split a group into blocks of images whose subject shows the same colors.

    Returns the whole group as one block unless the palettes form clearly separate clusters.
    """
    whole_group = [list(indices)]
    count = len(indices)
    if not MIN_AXIS_MEMBERS <= count <= MAX_SUBJECT_COLOR_BLOCK_MEMBERS or not subjects:
        return whole_group
    palettes = [subjects[index].palette for index in indices]
    if any(palette is None for palette in palettes):
        return whole_group

    scores = _PaletteScores(palettes)
    clusters = _cluster_by_pair_scores(
        count,
        scores,
        threshold=SUBJECT_COLOR_BLOCK_THRESHOLD,
        tone_rescue_margin=0.0,
        tone_rescue_threshold=1.0,
        progress_callback=None,
        cancel_callback=cancel_callback,
    )
    clustered = {position for cluster in clusters for position in cluster}
    if len(clustered) < MIN_SUBJECT_COLOR_BLOCK_COVERAGE * count:
        return whole_group
    blocks = clusters + [[position] for position in range(count) if position not in clustered]
    if len(blocks) < 2:
        return whole_group

    block_of = {position: number for number, block in enumerate(blocks) for position in block}
    ambiguous = 0
    for position in range(count):
        _raise_if_cancelled(cancel_callback)
        own_match = min(
            (
                scores.score(position, other)
                for other in blocks[block_of[position]]
                if other != position
            ),
            default=0.0,
        )
        own_match = max(own_match, SUBJECT_COLOR_BLOCK_THRESHOLD)
        if any(
            block_of[other] != block_of[position]
            and scores.score(position, other) >= own_match - SUBJECT_COLOR_BLOCK_GAP
            for other in range(count)
        ):
            ambiguous += 1
    if ambiguous > MAX_AMBIGUOUS_BLOCK_SHARE * count:
        return whole_group

    blocks.sort(key=lambda block: block[0])
    return [[indices[position] for position in block] for block in blocks]


def _order_blocks(
    blocks: list[list[int]],
    subjects: dict[int, SubjectObservation],
    pair_scores: _PairScores,
    cancel_callback: Callable[[], bool] | None,
) -> tuple[list[list[int]], bool]:
    """Order blocks and report whether their median tone shares determined the sequence."""
    first_seen = [min(block) for block in blocks]
    tone_shares = [
        sorted(
            subjects[index].tone_share
            for index in block
            if subjects[index].tone_share is not None
        )
        for block in blocks
    ]
    if all(len(values) == len(block) for values, block in zip(tone_shares, blocks)):
        medians = [values[(len(values) - 1) // 2] for values in tone_shares]
        if max(medians) - min(medians) >= MIN_TONE_SPREAD_BETWEEN_BLOCKS:
            order = sorted(
                range(len(blocks)),
                key=lambda number: (medians[number], first_seen[number]),
            )
            return [blocks[number] for number in order], True

    block_count = len(blocks)
    similarities = [array("d", [1.0]) * block_count for _ in range(block_count)]
    for left in range(block_count):
        _raise_if_cancelled(cancel_callback)
        for right in range(left + 1, block_count):
            cross_scores = [
                pair_scores.score(left_index, right_index)
                for left_index in blocks[left]
                for right_index in blocks[right]
            ]
            similarities[left][right] = similarities[right][left] = (
                sum(cross_scores) / len(cross_scores)
            )
    path = _visual_path_positions(similarities, first_seen, cancel_callback)
    if path is None:
        return list(blocks), False
    if _reads_backwards([first_seen[position] for position in path]):
        path.reverse()
    return [blocks[position] for position in path], False


def _order_block(
    block: list[int],
    visual_path: list[int],
    subjects: dict[int, SubjectObservation],
    features: Sequence[ImageGroupingFeatures],
    *,
    use_capture_context: bool,
    use_tone_share: bool = True,
    face_tone_share: dict[int, float] | None = None,
    pair_scores: _PairScores | None = None,
) -> tuple[list[int], str | None]:
    """Order one block along a subject axis when one is clear, else along *visual_path*."""
    if len(block) >= 3 and subjects:
        movement = _movement_axis(block, subjects)
        if movement is not None:
            ordered = sorted(block, key=lambda index: (movement[index], index))
            return (
                _orient_group_path(ordered, features, use_capture_context=use_capture_context),
                REASON_SUBJECT_MOVEMENT,
            )
        tone_share = None
        if use_tone_share and face_tone_share is not None and pair_scores is not None:
            tone_share = _face_tone_share_axis(block, face_tone_share, pair_scores)
        elif use_tone_share:
            tone_share = _tone_share_axis(block, subjects)
        if tone_share is not None:
            return sorted(block, key=lambda index: (tone_share[index], index)), REASON_TONE_PROGRESSION
    return visual_path, (REASON_VISUAL_CONTINUITY if visual_path != block else None)


def _movement_axis(
    block: Sequence[int],
    subjects: dict[int, SubjectObservation],
) -> dict[int, float] | None:
    """Return each image's coordinate along the scale change or line the subject follows."""
    if len(block) < MIN_AXIS_MEMBERS:
        return None
    observations = [subjects[index] for index in block]
    if any(observation.position is None for observation in observations):
        return None
    count = len(block)

    # An approaching or retreating subject also drifts in the frame, so scale is read first.
    sizes = [observation.size for observation in observations]
    if all(size is not None and size > 0.0 for size in sizes):
        log_sizes = [math.log(size) for size in sizes]
        mean_log_size = sum(log_sizes) / count
        spread = math.sqrt(sum((value - mean_log_size) ** 2 for value in log_sizes) / count)
        if spread >= MIN_SCALE_SPREAD:
            return dict(zip(block, log_sizes))

    positions = [observation.position for observation in observations]
    mean_x = sum(position[0] for position in positions) / count
    mean_y = sum(position[1] for position in positions) / count
    var_x = sum((position[0] - mean_x) ** 2 for position in positions) / count
    var_y = sum((position[1] - mean_y) ** 2 for position in positions) / count
    covariance = sum(
        (position[0] - mean_x) * (position[1] - mean_y) for position in positions
    ) / count
    total_variance = var_x + var_y
    if total_variance <= 0.0:
        return None
    major_variance = (total_variance / 2.0) + math.hypot((var_x - var_y) / 2.0, covariance)
    typical_extent = sum(observation.extent for observation in observations) / count
    required_spread = max(MIN_MOVEMENT_SPREAD, MIN_MOVEMENT_TRAVEL * typical_extent)
    if (
        major_variance / total_variance < MIN_MOVEMENT_LINEARITY
        or math.sqrt(major_variance) < required_spread
    ):
        return None
    angle = 0.5 * math.atan2(2.0 * covariance, var_x - var_y)
    axis_x, axis_y = math.cos(angle), math.sin(angle)
    return {
        index: ((position[0] - mean_x) * axis_x) + ((position[1] - mean_y) * axis_y)
        for index, position in zip(block, positions)
    }


def _tone_share_axis(
    block: Sequence[int],
    subjects: dict[int, SubjectObservation],
) -> dict[int, float] | None:
    observations = [subjects[index] for index in block]
    tone_shares = [observation.tone_share for observation in observations]
    if any(tone_share is None for tone_share in tone_shares):
        return None
    if max(tone_shares) - min(tone_shares) < MIN_TONE_SPREAD_IN_BLOCK:
        return None
    # Subjects without a size share one region of a fixed scene, which frames them alike.
    sizes = [observation.size for observation in observations if observation.size is not None]
    if sizes and (
        len(sizes) < len(observations)
        or min(sizes) <= 0.0
        or max(sizes) > MAX_TONE_SIZE_RATIO * min(sizes)
    ):
        return None
    return dict(zip(block, tone_shares))


def _face_tone_share_by_picture(faces: Sequence[Sequence[FaceDescription]]) -> dict[int, float]:
    """Collect the tone share measured relative to the largest face in each frame."""
    readings: dict[int, float] = {}
    for index, described in enumerate(faces):
        if described:
            reading = max(described, key=lambda face: face.size).face_tone_share
            if reading is not None:
                readings[index] = reading
    return readings


def _group_face_tone_share(
    indices: Sequence[int],
    face_tone_share: dict[int, float],
) -> dict[int, float] | None:
    """Select face-based tone readings for ordering a group.

    None requests the subject estimate when samples are sparse. An empty mapping disables tone ordering when the measured shares are too similar.
    """
    readings = sorted(face_tone_share[index] for index in indices if index in face_tone_share)
    if len(readings) < max(MIN_AXIS_MEMBERS, MIN_FACE_TONE_SAMPLE_FRACTION * len(indices)):
        return None
    outliers = max(1, len(readings) // 10)
    if readings[-1 - outliers] - readings[outliers] < MIN_GROUP_TONE_SPREAD:
        return {}
    return {index: face_tone_share[index] for index in indices if index in face_tone_share}


def _face_tone_share_axis(
    block: Sequence[int],
    face_tone_share: dict[int, float],
    pair_scores: _PairScores,
) -> dict[int, float] | None:
    """Order a block by face-based tone share when the readings vary clearly.

    Frames without a reading inherit the value of their closest match.
    """
    read = [index for index in block if index in face_tone_share]
    if len(read) < MIN_AXIS_MEMBERS or len(read) < MIN_FACE_TONE_SAMPLE_FRACTION * len(block):
        return None
    readings = [face_tone_share[index] for index in read]
    if max(readings) - min(readings) < MIN_TONE_SPREAD_IN_BLOCK:
        return None
    axis = dict(zip(read, readings))
    for index in block:
        if index not in face_tone_share:
            closest = max(read, key=lambda other: (pair_scores.score(index, other), -other))
            axis[index] = face_tone_share[closest]
    return axis


def _runs_by_face_tone_share(
    runs: list[list[int]],
    face_tone_share: dict[int, float],
) -> list[list[int]] | None:
    """Order runs by median tone share when their medians are distinct.

    A run in which no face gave a reading stays behind the run it followed.
    """
    medians: list[float | None] = []
    for run in runs:
        readings = sorted(face_tone_share[index] for index in run if index in face_tone_share)
        medians.append(readings[(len(readings) - 1) // 2] if readings else None)
    known = [value for value in medians if value is not None]
    if len(known) < 2 or max(known) - min(known) < MIN_TONE_SPREAD_BETWEEN_BLOCKS:
        return None
    for number, value in enumerate(medians):
        if value is None:
            medians[number] = medians[number - 1] if number else known[0]
    order = sorted(range(len(runs)), key=lambda number: (medians[number], number))
    return [runs[number] for number in order]


def _adjacent_average(path: Sequence[int], pair_scores: _PairScores) -> float:
    return sum(map(pair_scores.score, path, path[1:])) / max(1, len(path) - 1)


def _order_group_indices(
    indices: list[int],
    features: Sequence[ImageGroupingFeatures],
    *,
    use_capture_context: bool,
    cancel_callback: Callable[[], bool] | None = None,
    pair_scores: _PairScores | None = None,
) -> list[int]:
    """Order a fixed group along its visual progression without changing membership."""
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

    path = _visual_path_positions(similarities, indices, cancel_callback)
    if path is None:
        return list(indices)
    return _orient_group_path(
        [indices[position] for position in path],
        features,
        use_capture_context=use_capture_context,
    )


def _visual_path_positions(
    similarities: Sequence[Sequence[float]],
    discovery_keys: Sequence[int],
    cancel_callback: Callable[[], bool] | None = None,
) -> list[int] | None:
    """Return the best ordering of the matrix positions, or None to keep discovery order.

    *discovery_keys* rank the positions in discovery order and break ties deterministically.
    """
    item_count = len(similarities)
    baseline = list(range(item_count))
    baseline_score = _path_similarity_score(baseline, similarities)
    mean_similarities = [
        sum(similarities[position][other] for other in range(item_count) if other != position)
        / max(1, item_count - 1)
        for position in range(item_count)
    ]
    peripheral_positions = sorted(
        range(item_count),
        key=lambda position: (mean_similarities[position], discovery_keys[position]),
    )[:ORDERING_MAX_STARTS]
    start_positions = list(dict.fromkeys([baseline[0], baseline[-1], *peripheral_positions]))

    greedy_candidates: list[tuple[float, list[int]]] = [(baseline_score, baseline)]
    for start_position in start_positions:
        _raise_if_cancelled(cancel_callback)
        path = _greedy_similarity_path(
            start_position,
            similarities,
            discovery_keys,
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

    minimum_score = baseline_score + (MIN_ORDERING_AVERAGE_GAIN * max(1, item_count - 1))
    _raise_if_cancelled(cancel_callback)
    sweep = spectral_order(similarities)
    if sweep is None:
        return best_path if best_score >= minimum_score else None

    # The path above is tuned on adjacent pairs only and can double back on itself; the
    # sweep cannot. Whichever accepted candidate scatters similar images least wins, and
    # discovery order is kept when it already is the cleanest progression.
    accepted = [
        path
        for path in (best_path, sweep)
        if _path_similarity_score(path, similarities) >= minimum_score
    ]
    if not accepted:
        return None
    chosen = min(accepted, key=lambda path: progression_cost(path, similarities))
    if progression_cost(baseline, similarities) <= progression_cost(chosen, similarities):
        return None
    return chosen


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
    """Pick the direction of a path, which the similarities alone cannot decide."""
    if use_capture_context:
        known_times = [
            features[index].captured_at
            for index in ordered_indices
            if features[index].captured_at is not None
        ]
        time_coverage = len(known_times) / max(1, len(ordered_indices))
        if len(known_times) >= 2 and time_coverage >= MIN_DIRECTION_TIME_COVERAGE:
            time_direction = _direction_vote(known_times)
            if time_direction < 0:
                return list(reversed(ordered_indices))
            if time_direction > 0:
                return ordered_indices

    if _reads_backwards(ordered_indices):
        return list(reversed(ordered_indices))
    return ordered_indices


def _reads_backwards(discovery_keys: Sequence[int]) -> bool:
    """Tell whether a sequence mostly runs against discovery order."""
    direction = _direction_vote(discovery_keys)
    return direction < 0 or (direction == 0 and discovery_keys[-1] < discovery_keys[0])


def _direction_vote(values: Sequence[float]) -> int:
    """Count the pairs that rise along the sequence minus the pairs that fall."""
    vote = 0
    for position, left in enumerate(values):
        for right in values[position + 1 :]:
            if right > left:
                vote += 1
            elif right < left:
                vote -= 1
    return vote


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
