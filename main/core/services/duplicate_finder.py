"""Duplicate detection service for discovered image tray cleanup.

This service supports:
1) exact duplicates (SHA-256)
2) near duplicates (aHash + dHash + SSIM-style confidence)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
from itertools import combinations
from operator import mul
import os
from pathlib import Path
import re
from typing import Callable

from PIL import Image

from ..exceptions import OperationCancelledError
from ..models import DuplicateRuleset
from ..path_utils import resolved_path_key, stable_path_sort_key
from .image_preview import open_oriented_preview


JPEG_FORMATS = frozenset({"JPEG", "MPO"})
LOSSLESS_FORMATS = frozenset({"PNG", "BMP"})
LOSSY_TIFF_COMPRESSIONS = frozenset({"jpeg", "tiff_jpeg"})
# Compression-quality scores run from 0 (heaviest loss) to 100 (lossless). Formats whose
# loss cannot be judged from the file get the neutral score.
NEUTRAL_COMPRESSION_SCORE = 50.0
LOSSLESS_COMPRESSION_SCORE = 100.0
RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
HASH_SIMILARITY_FLOOR = 0.90
# Width of the aHash and dHash values concatenated into one neighbor-search key.
COMBINED_HASH_KEY_BITS = 128
# Neighbor-search chunks this wide are rarely shared by unrelated keys, while the number of
# near-identical bit patterns probed per chunk stays small for the supported radii.
NEIGHBOR_INDEX_CHUNK_BITS = 18
MIN_HASH_SIMILARITY_FLOOR = 0.85
LUMA_SIGNATURE_SIZE = 32
LUMA_SIGNATURE_LENGTH = LUMA_SIGNATURE_SIZE * LUMA_SIGNATURE_SIZE
# Files sharing a size are first split by a digest of this many leading bytes, so only
# files that still collide are read in full.
EXACT_MATCH_PREFIX_BYTES = 64 * 1024
FEATURE_EXTRACTION_PARALLEL_THRESHOLD = 512
FEATURE_EXTRACTION_MAX_WORKERS = max(1, min(8, os.cpu_count() or 1))
SEQUENCE_HINT_WORDS = {
    "img",
    "image",
    "frame",
    "shot",
    "scan",
    "page",
    "dsc",
    "pic",
    "photo",
    "capture",
    "still",
}


@dataclass(frozen=True)
class DuplicateCandidate:
    path: Path
    file_size: int
    width: int
    height: int
    compression_quality_score: float
    ahash: int
    dhash: int

    @property
    def pixel_count(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class DuplicateGroup:
    keeper_path: Path
    duplicate_paths: tuple[Path, ...]
    confidence: float
    reason: str
    keeper_reason: str = ""


@dataclass(frozen=True)
class DuplicateScanResult:
    groups: list[DuplicateGroup]
    compared_pairs: int
    truncated: bool
    confidence_threshold: float


@dataclass(frozen=True)
class _LumaSignature:
    values: bytes
    total: int
    sum_squares: int


EMPTY_LUMA_SIGNATURE = _LumaSignature(bytes(LUMA_SIGNATURE_LENGTH), 0, 0)


@dataclass(frozen=True)
class _ParsedSequenceEntry:
    path_key: str
    family_key: tuple[str, str, int, int]
    number: int
    pad_width: int
    base_confidence: int
    terminal_number: bool
    has_copy_marker: bool
    has_variant_marker: bool


@dataclass(frozen=True)
class _SequenceScoreDetail:
    score: int
    distinct_number_count: int
    adjacent_neighbor_count: int
    same_number_variant_count: int
    has_copy_marker: bool
    has_variant_marker: bool


@dataclass(frozen=True)
class _SequenceContext:
    scores: dict[str, _SequenceScoreDetail]


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
            return
        if self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
            return
        self.parent[rb] = ra
        self.rank[ra] += 1


class _HammingNeighborIndex:
    """Exact radius search over fixed-width integer keys under Hamming distance.

    Keys are split into chunks. Two keys within *max_distance* of each other differ by at
    most ``max_distance // chunk_count`` bits on at least one chunk, so a query only verifies
    the keys that share a near-identical chunk instead of measuring every stored key.
    """

    def __init__(self, key_bits: int, max_distance: int) -> None:
        self._max_distance = max(0, min(int(max_distance), key_bits))
        chunk_count = max(1, key_bits // NEIGHBOR_INDEX_CHUNK_BITS)
        chunk_tolerance = self._max_distance // chunk_count
        base_bits, wider_chunks = divmod(key_bits, chunk_count)
        # Per chunk: its shift, its mask, and every bit pattern within the tolerance.
        self._chunks: list[tuple[int, int, tuple[int, ...]]] = []
        shift = 0
        for chunk_index in range(chunk_count):
            bits = base_bits + (1 if chunk_index < wider_chunks else 0)
            variations = tuple(
                sum(1 << bit for bit in flipped_bits)
                for flip_count in range(chunk_tolerance + 1)
                for flipped_bits in combinations(range(bits), flip_count)
            )
            self._chunks.append((shift, (1 << bits) - 1, variations))
            shift += bits
        self._buckets: list[dict[int, list[tuple[int, int]]]] = [{} for _ in self._chunks]

    def add(self, index: int, value: int) -> None:
        entry = (index, value)
        for (shift, mask, _variations), buckets in zip(self._chunks, self._buckets):
            buckets.setdefault((value >> shift) & mask, []).append(entry)

    def query(self, value: int) -> list[int]:
        """Return the indices of stored keys within the configured distance of *value*."""
        max_distance = self._max_distance
        results: list[int] = []
        checked: set[int] = set()
        for (shift, mask, variations), buckets in zip(self._chunks, self._buckets):
            chunk = (value >> shift) & mask
            for variation in variations:
                bucket = buckets.get(chunk ^ variation)
                if bucket is None:
                    continue
                for index, other in bucket:
                    if index in checked:
                        continue
                    checked.add(index)
                    if _hamming64(value, other) <= max_distance:
                        results.append(index)
        return results


def find_duplicate_groups(
    paths: list[Path],
    confidence_threshold: float = 0.97,
    include_near_duplicates: bool = True,
    max_pairwise_checks: int = 200_000,
    ruleset: DuplicateRuleset | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> DuplicateScanResult:
    """Find exact and near duplicate groups using a confidence threshold."""
    normalized_threshold = max(0.5, min(1.0, float(confidence_threshold)))
    effective_hash_similarity_floor = max(
        MIN_HASH_SIMILARITY_FLOOR,
        min(HASH_SIMILARITY_FLOOR, normalized_threshold),
    )
    normalized_ruleset = ruleset or DuplicateRuleset()

    candidates = _build_candidates(
        paths,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )

    if len(candidates) < 2:
        return DuplicateScanResult([], 0, False, normalized_threshold)

    sequence_context = _build_sequence_context(candidates)

    dsu = _DisjointSet(len(candidates))
    compared_pairs = 0
    truncated = False

    # Exact matches are clustered first so the near-match stage can skip them cheaply.
    exact_keys_by_index, exact_buckets = _compute_exact_duplicate_keys(
        candidates,
        cancel_callback=cancel_callback,
    )

    for indices in exact_buckets.values():
        if len(indices) < 2:
            continue
        first = indices[0]
        for idx in indices[1:]:
            dsu.union(first, idx)

    if include_near_duplicates:
        near_candidate_indices = [
            idx for idx, candidate in enumerate(candidates) if _is_near_match_candidate(candidate)
        ]
        total_candidates = len(near_candidate_indices)
        total_pair_budget = max(1, max_pairwise_checks) if max_pairwise_checks > 0 else max(
            1,
            (total_candidates * max(0, total_candidates - 1)) // 2,
        )
        luma_cache: dict[int, _LumaSignature] = {}
        # Every pair inside this distance already meets the hash-similarity floor.
        max_hash_distance = _max_combined_hash_distance(effective_hash_similarity_floor)

        for candidate_index, neighbor_indices in _iter_near_candidate_neighbors(
            candidates,
            near_candidate_indices,
            max_hash_distance,
            cancel_callback=cancel_callback,
        ):
            for neighbor_index in neighbor_indices:
                if cancel_callback is not None and cancel_callback():
                    raise OperationCancelledError()
                if max_pairwise_checks > 0 and compared_pairs >= max_pairwise_checks:
                    truncated = True
                    break

                if _is_exact_duplicate_pair(candidate_index, neighbor_index, exact_keys_by_index):
                    continue

                compared_pairs += 1
                confidence = _pair_confidence(candidate_index, neighbor_index, candidates, luma_cache)
                if confidence >= normalized_threshold:
                    dsu.union(candidate_index, neighbor_index)
                if progress_callback is not None and (
                    compared_pairs == 1 or compared_pairs % 1000 == 0
                ):
                    progress_callback(
                        "comparisons",
                        min(compared_pairs, total_pair_budget),
                        total_pair_budget,
                    )

            if truncated:
                break

        if progress_callback is not None and compared_pairs > 0 and compared_pairs % 1000 != 0:
            progress_callback(
                "comparisons",
                min(compared_pairs, total_pair_budget),
                total_pair_budget,
            )

    components: dict[int, list[int]] = {}
    for idx in range(len(candidates)):
        root = dsu.find(idx)
        components.setdefault(root, []).append(idx)

    groups: list[DuplicateGroup] = []
    for indices in components.values():
        if len(indices) < 2:
            continue

        component_candidates = [candidates[idx] for idx in indices]
        ranked = sorted(
            component_candidates,
            key=lambda candidate: _keeper_sort_key(
                candidate,
                normalized_ruleset,
                sequence_context,
            ),
        )
        keeper = ranked[0]
        duplicates = tuple(candidate.path for candidate in ranked[1:])
        if not duplicates:
            continue

        exact_only = _component_is_exact_only(indices, exact_keys_by_index)
        group_confidence = 1.0 if exact_only else normalized_threshold
        reason = "exact_sha256" if exact_only else "near_similarity"
        keeper_reason = _describe_keeper_choice(
            keeper,
            ranked[1:],
            normalized_ruleset,
            sequence_context,
        )
        groups.append(
            DuplicateGroup(
                keeper_path=keeper.path,
                duplicate_paths=duplicates,
                confidence=group_confidence,
                reason=reason,
                keeper_reason=keeper_reason,
            )
        )

    groups.sort(key=lambda group: stable_path_sort_key(group.keeper_path))
    return DuplicateScanResult(
        groups=groups,
        compared_pairs=compared_pairs,
        truncated=truncated,
        confidence_threshold=normalized_threshold,
    )


def _sha256(path: Path, max_bytes: int | None = None) -> str | None:
    """Digest the whole file, or only its first *max_bytes* bytes when given."""
    hasher = hashlib.sha256()
    remaining = max_bytes
    try:
        with path.open("rb") as f:
            while remaining is None or remaining > 0:
                read_size = 1024 * 1024 if remaining is None else min(1024 * 1024, remaining)
                chunk = f.read(read_size)
                if not chunk:
                    break
                hasher.update(chunk)
                if remaining is not None:
                    remaining -= len(chunk)
    except Exception:
        return None
    return hasher.hexdigest()


def _build_candidates(
    paths: list[Path],
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> list[DuplicateCandidate]:
    total_paths = len(paths)
    # Large scans switch to process-based feature extraction to keep UI work bounded.
    if total_paths >= FEATURE_EXTRACTION_PARALLEL_THRESHOLD and FEATURE_EXTRACTION_MAX_WORKERS > 1:
        return _build_candidates_parallel(
            paths,
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
    return _build_candidates_serial(
        paths,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )


def _build_candidates_serial(
    paths: list[Path],
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> list[DuplicateCandidate]:
    candidates: list[DuplicateCandidate] = []
    seen_identity_keys: set[str] = set()
    total_paths = len(paths)
    for index, path in enumerate(paths, start=1):
        if cancel_callback is not None and cancel_callback():
            raise OperationCancelledError()
        _collect_candidate(_extract_candidate_payload(str(path)), candidates, seen_identity_keys)
        if progress_callback is not None and (index == total_paths or index % 25 == 0):
            progress_callback("features", index, max(1, total_paths))
    return candidates


def _build_candidates_parallel(
    paths: list[Path],
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> list[DuplicateCandidate]:
    total_paths = len(paths)
    path_strings = [str(path) for path in paths]
    candidates: list[DuplicateCandidate] = []
    seen_identity_keys: set[str] = set()
    chunksize = _parallel_feature_chunksize(total_paths)

    with ProcessPoolExecutor(max_workers=FEATURE_EXTRACTION_MAX_WORKERS) as executor:
        for index, payload in enumerate(
            executor.map(_extract_candidate_payload, path_strings, chunksize=chunksize),
            start=1,
        ):
            if cancel_callback is not None and cancel_callback():
                executor.shutdown(wait=False, cancel_futures=True)
                raise OperationCancelledError()

            _collect_candidate(payload, candidates, seen_identity_keys)

            if progress_callback is not None and (index == total_paths or index % 25 == 0):
                progress_callback("features", index, max(1, total_paths))

    return candidates


def _parallel_feature_chunksize(total_paths: int) -> int:
    workers = max(1, FEATURE_EXTRACTION_MAX_WORKERS)
    return max(8, min(128, total_paths // max(1, workers * 8)))


def _extract_candidate_payload(
    path_string: str,
) -> tuple[str, str, int, int, int, float, int, int] | None:
    path = Path(path_string)
    if not path.exists() or not path.is_file():
        return None

    try:
        file_size = int(path.stat().st_size)
    except Exception:
        return None

    width = 0
    height = 0
    compression_quality_score = NEUTRAL_COMPRESSION_SCORE
    ahash = 0
    dhash = 0

    try:
        with Image.open(path) as img:
            compression_quality_score = _compression_quality_score(img)
            preview, (width, height) = open_oriented_preview(img)
            grayscale = preview.convert("L")
            ahash = _average_hash(grayscale, hash_size=8)
            dhash = _difference_hash(grayscale, hash_size=8)
    except Exception:
        pass

    return (
        path_string,
        resolved_path_key(path),
        file_size,
        max(0, int(width)),
        max(0, int(height)),
        float(compression_quality_score),
        ahash,
        dhash,
    )


def _collect_candidate(
    payload: tuple[str, str, int, int, int, float, int, int] | None,
    candidates: list[DuplicateCandidate],
    seen_identity_keys: set[str],
) -> None:
    """Append the payload's candidate unless an earlier candidate is the same file.

    Overlapping sources can list one file under several spellings (a junction, a symlink, a
    mapped drive). Such entries must never be reported as duplicates of one another, because
    removing the "duplicate" would remove the only copy.
    """
    if payload is None:
        return

    (
        path_string,
        identity_key,
        file_size,
        width,
        height,
        compression_quality_score,
        ahash,
        dhash,
    ) = payload
    if identity_key in seen_identity_keys:
        return
    seen_identity_keys.add(identity_key)
    candidates.append(
        DuplicateCandidate(
            path=Path(path_string),
            file_size=file_size,
            width=width,
            height=height,
            compression_quality_score=compression_quality_score,
            ahash=ahash,
            dhash=dhash,
        )
    )


def _average_hash(image: Image.Image, hash_size: int = 8) -> int:
    values = image.resize((hash_size, hash_size), RESAMPLE_BILINEAR).tobytes()
    if not values:
        return 0

    avg = sum(values) / len(values)
    bits = 0
    for value in values:
        bits = (bits << 1) | (1 if value >= avg else 0)
    return bits


def _difference_hash(image: Image.Image, hash_size: int = 8) -> int:
    values = image.resize((hash_size + 1, hash_size), RESAMPLE_BILINEAR).tobytes()
    if not values:
        return 0

    bits = 0
    row_width = hash_size + 1
    for row in range(hash_size):
        start = row * row_width
        for col in range(hash_size):
            left = values[start + col]
            right = values[start + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def _load_luma_bytes(path: Path) -> bytes:
    try:
        with Image.open(path) as img:
            preview, _ = open_oriented_preview(img)
            grayscale = preview.convert("L")
            size = (LUMA_SIGNATURE_SIZE, LUMA_SIGNATURE_SIZE)
            return grayscale.resize(size, RESAMPLE_BILINEAR).tobytes()
    except Exception:
        return EMPTY_LUMA_SIGNATURE.values


def _load_luma_signature(path: Path) -> _LumaSignature:
    values = _load_luma_bytes(path)
    return _LumaSignature(values, sum(values), sum(map(mul, values, values)))


def _compression_quality_score(image: Image.Image) -> float:
    """Score how little compression loss the opened file carries.

    *image* must be the file as opened: decoded, converted, or transposed copies no longer
    carry the source format or the JPEG quantization tables.
    """
    image_format = image.format
    if image_format in LOSSLESS_FORMATS:
        return LOSSLESS_COMPRESSION_SCORE
    if image_format == "TIFF":
        if image.info.get("compression") in LOSSY_TIFF_COMPRESSIONS:
            return NEUTRAL_COMPRESSION_SCORE
        return LOSSLESS_COMPRESSION_SCORE
    if image_format not in JPEG_FORMATS:
        return NEUTRAL_COMPRESSION_SCORE

    info_quality = image.info.get("quality")
    if isinstance(info_quality, int):
        return float(max(1, min(100, info_quality)))

    quantization = getattr(image, "quantization", None)
    if not isinstance(quantization, dict) or not quantization:
        return NEUTRAL_COMPRESSION_SCORE

    q_values: list[int] = []
    for table in quantization.values():
        if isinstance(table, (list, tuple)):
            for value in table:
                if isinstance(value, int):
                    q_values.append(value)

    if not q_values:
        return NEUTRAL_COMPRESSION_SCORE

    avg_q = sum(q_values) / len(q_values)
    # Lower JPEG quantization values generally indicate better quality.
    normalized = 100.0 - ((avg_q / 255.0) * 100.0)
    return max(0.0, min(100.0, normalized))


def _compute_exact_duplicate_keys(
    candidates: list[DuplicateCandidate],
    cancel_callback: Callable[[], bool] | None = None,
) -> tuple[dict[int, tuple[int, str]], dict[tuple[int, str], list[int]]]:
    size_buckets: dict[int, list[int]] = {}
    for idx, candidate in enumerate(candidates):
        size_buckets.setdefault(candidate.file_size, []).append(idx)

    exact_keys_by_index: dict[int, tuple[int, str]] = {}
    exact_buckets: dict[tuple[int, str], list[int]] = {}
    for file_size, indices in size_buckets.items():
        if len(indices) < 2:
            continue

        prefix_buckets: dict[str, list[int]] = {}
        for idx in indices:
            if cancel_callback is not None and cancel_callback():
                raise OperationCancelledError()
            prefix_digest = _sha256(candidates[idx].path, max_bytes=EXACT_MATCH_PREFIX_BYTES)
            if prefix_digest:
                prefix_buckets.setdefault(prefix_digest, []).append(idx)

        for prefix_digest, prefix_indices in prefix_buckets.items():
            if len(prefix_indices) < 2:
                continue
            for idx in prefix_indices:
                if cancel_callback is not None and cancel_callback():
                    raise OperationCancelledError()
                sha256 = (
                    prefix_digest
                    if file_size <= EXACT_MATCH_PREFIX_BYTES
                    else _sha256(candidates[idx].path)
                )
                if not sha256:
                    continue

                key = (file_size, sha256)
                exact_keys_by_index[idx] = key
                exact_buckets.setdefault(key, []).append(idx)

    return exact_keys_by_index, exact_buckets


def _combined_hash_key(candidate: DuplicateCandidate) -> int:
    # Hamming distance between concatenated keys equals ahash distance + dhash distance,
    # which is exactly the quantity the combined hash similarity is computed from.
    return (candidate.ahash << 64) | candidate.dhash


def _iter_near_candidate_neighbors(
    candidates: list[DuplicateCandidate],
    candidate_indices: list[int],
    max_hash_distance: int,
    cancel_callback: Callable[[], bool] | None = None,
):
    """Yield each candidate with the earlier candidates within *max_hash_distance*.

    Querying before inserting reports every qualifying pair exactly once.
    """
    index = _HammingNeighborIndex(COMBINED_HASH_KEY_BITS, max_hash_distance)
    for candidate_index in candidate_indices:
        if cancel_callback is not None and cancel_callback():
            raise OperationCancelledError()

        key = _combined_hash_key(candidates[candidate_index])
        neighbor_indices = index.query(key)
        index.add(candidate_index, key)
        if neighbor_indices:
            neighbor_indices.sort()
            yield candidate_index, neighbor_indices


def _max_combined_hash_distance(hash_similarity_floor: float) -> int:
    normalized_floor = max(0.0, min(1.0, float(hash_similarity_floor)))
    return max(0, int(COMBINED_HASH_KEY_BITS * (1.0 - normalized_floor)))


def _get_luma_signature(
    candidate_index: int,
    candidates: list[DuplicateCandidate],
    luma_cache: dict[int, _LumaSignature],
) -> _LumaSignature:
    signature = luma_cache.get(candidate_index)
    if signature is not None:
        return signature

    # Luma signatures are loaded lazily because only a subset of candidate pairs reach confirmation.
    signature = _load_luma_signature(candidates[candidate_index].path)
    luma_cache[candidate_index] = signature
    return signature


def _pair_confidence(
    left_index: int,
    right_index: int,
    candidates: list[DuplicateCandidate],
    luma_cache: dict[int, _LumaSignature],
) -> float:
    """Blend perceptual-hash agreement with structural similarity of the luma signatures."""
    hash_similarity = _combined_hash_similarity(candidates[left_index], candidates[right_index])
    ssim_score = _ssim_from_luma(
        _get_luma_signature(left_index, candidates, luma_cache),
        _get_luma_signature(right_index, candidates, luma_cache),
    )
    return (0.55 * hash_similarity) + (0.45 * ssim_score)


def _is_exact_duplicate_pair(
    left_index: int,
    right_index: int,
    exact_keys_by_index: dict[int, tuple[int, str]],
) -> bool:
    left_key = exact_keys_by_index.get(left_index)
    if left_key is None:
        return False
    return left_key == exact_keys_by_index.get(right_index)


def _is_near_match_candidate(candidate: DuplicateCandidate) -> bool:
    return candidate.width > 0 and candidate.height > 0


def _combined_hash_similarity(a: DuplicateCandidate, b: DuplicateCandidate) -> float:
    ahash_distance = _hamming64(a.ahash, b.ahash)
    dhash_distance = _hamming64(a.dhash, b.dhash)
    hash_similarity = 1.0 - (
        0.5 * (ahash_distance / 64.0)
        + 0.5 * (dhash_distance / 64.0)
    )
    return max(0.0, min(1.0, hash_similarity))


def _hamming64(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def _ssim_from_luma(a: _LumaSignature, b: _LumaSignature) -> float:
    n = len(a.values)
    if n == 0 or n != len(b.values):
        return 0.0

    # Moments come from exact integer sums; only the cross product is computed per pair.
    n_squared = n * n
    mean_a = a.total / n
    mean_b = b.total / n
    var_a = ((n * a.sum_squares) - (a.total * a.total)) / n_squared
    var_b = ((n * b.sum_squares) - (b.total * b.total)) / n_squared
    cov_ab = ((n * sum(map(mul, a.values, b.values))) - (a.total * b.total)) / n_squared

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    numerator = (2 * mean_a * mean_b + c1) * (2 * cov_ab + c2)
    denominator = (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2)
    if denominator <= 0:
        return 0.0

    ssim = numerator / denominator
    return max(0.0, min(1.0, float(ssim)))


def _component_is_exact_only(
    component_indices: list[int],
    exact_keys_by_index: dict[int, tuple[int, str]],
) -> bool:
    if not component_indices:
        return False

    first_key = exact_keys_by_index.get(component_indices[0])
    if first_key is None:
        return False

    for candidate_index in component_indices[1:]:
        if exact_keys_by_index.get(candidate_index) != first_key:
            return False
    return True


def _build_sequence_context(candidates: list[DuplicateCandidate]) -> _SequenceContext:
    # Sequence scoring helps choose the keeper when filenames suggest one image belongs to an ordered run.
    entries: list[_ParsedSequenceEntry] = []
    for candidate in candidates:
        entry = _parse_sequence_entry(candidate.path)
        if entry is not None:
            entries.append(entry)

    if not entries:
        return _SequenceContext(scores={})

    families: dict[tuple[str, str, int, int], list[_ParsedSequenceEntry]] = {}
    for entry in entries:
        families.setdefault(entry.family_key, []).append(entry)

    scores: dict[str, _SequenceScoreDetail] = {}
    for members in families.values():
        if not members:
            continue

        distinct_numbers = {member.number for member in members}
        number_variant_counts: dict[int, int] = {}
        pad_width_counts: dict[int, int] = {}
        for member in members:
            number_variant_counts[member.number] = number_variant_counts.get(member.number, 0) + 1
            pad_width_counts[member.pad_width] = pad_width_counts.get(member.pad_width, 0) + 1

        modal_pad_width = _modal_pad_width(pad_width_counts)
        for member in members:
            adjacent_neighbor_count = int((member.number - 1) in distinct_numbers) + int(
                (member.number + 1) in distinct_numbers
            )
            same_number_variant_count = max(0, number_variant_counts.get(member.number, 1) - 1)

            score = 0
            if len(distinct_numbers) >= 2:
                score += 2
                if len(distinct_numbers) >= 3:
                    score += 3
                if len(distinct_numbers) >= 5:
                    score += 2
                score += adjacent_neighbor_count * 2
                if member.pad_width >= 2 and member.pad_width == modal_pad_width:
                    score += 1
                if member.terminal_number:
                    score += 1
                if member.base_confidence >= 6:
                    score += 1
            elif same_number_variant_count > 0 and not member.has_copy_marker:
                score += 2

            if member.has_variant_marker:
                score -= 2
            if member.has_copy_marker:
                score -= 8

            scores[member.path_key] = _SequenceScoreDetail(
                score=max(0, score),
                distinct_number_count=len(distinct_numbers),
                adjacent_neighbor_count=adjacent_neighbor_count,
                same_number_variant_count=same_number_variant_count,
                has_copy_marker=member.has_copy_marker,
                has_variant_marker=member.has_variant_marker,
            )

    return _SequenceContext(scores=scores)


def _parse_sequence_entry(path: Path) -> _ParsedSequenceEntry | None:
    stem = path.stem.lower().strip()
    if not stem:
        return None

    base_stem, has_copy_marker, has_variant_marker = _strip_sequence_suffix_markers(stem)
    numeric_matches = list(re.finditer(r"\d+", base_stem))
    if not numeric_matches:
        return None

    best_match: re.Match[str] | None = None
    best_score: int | None = None
    best_index = -1
    best_prefix_norm = ""
    best_suffix_norm = ""

    total_matches = len(numeric_matches)
    for token_index, match in enumerate(numeric_matches):
        prefix = base_stem[: match.start()]
        suffix = base_stem[match.end() :]
        prefix_norm = _normalize_sequence_text(prefix)
        suffix_norm = _normalize_sequence_text(suffix)
        score = _sequence_token_confidence(
            match.group(),
            prefix,
            suffix,
            prefix_norm,
            suffix_norm,
            token_index,
            total_matches,
        )
        if best_score is None or score > best_score:
            best_match = match
            best_score = score
            best_index = token_index
            best_prefix_norm = prefix_norm
            best_suffix_norm = suffix_norm

    if best_match is None or best_score is None:
        return None

    token_text = best_match.group()
    try:
        number = int(token_text)
    except Exception:
        return None

    return _ParsedSequenceEntry(
        path_key=str(path),
        family_key=(best_prefix_norm, best_suffix_norm, best_index, total_matches),
        number=number,
        pad_width=len(token_text),
        base_confidence=max(0, int(best_score)),
        terminal_number=best_index == (total_matches - 1) and not best_suffix_norm,
        has_copy_marker=has_copy_marker,
        has_variant_marker=has_variant_marker,
    )


def _strip_sequence_suffix_markers(stem: str) -> tuple[str, bool, bool]:
    working = stem.strip()
    has_copy_marker = False
    has_variant_marker = False

    while working:
        original = working
        bracket_copy = re.search(r"(?:\s*[_\-.]*)?[\(\[]\d+[\)\]]$", working)
        if bracket_copy is not None and working[: bracket_copy.start()].strip(" _-."):
            has_copy_marker = True
            working = working[: bracket_copy.start()].rstrip(" _-.")
            continue

        copy_suffix = re.search(
            r"(?:[\s_\-.]+(?:copy|duplicate))(?:[\s_\-.]*\d+)?$",
            working,
        )
        if copy_suffix is not None and working[: copy_suffix.start()].strip(" _-."):
            has_copy_marker = True
            working = working[: copy_suffix.start()].rstrip(" _-.")
            continue

        variant_suffix = re.search(
            r"(?:[\s_\-.]+(?:edit(?:ed)?|final|export(?:ed)?|filtered|adjusted|retouch(?:ed)?))$",
            working,
        )
        if variant_suffix is not None and working[: variant_suffix.start()].strip(" _-."):
            has_variant_marker = True
            working = working[: variant_suffix.start()].rstrip(" _-.")
            continue

        if working == original:
            break

    return working or stem.strip(), has_copy_marker, has_variant_marker


def _normalize_sequence_text(value: str) -> str:
    normalized = re.sub(r"[\s_\-.\(\)\[\]]+", " ", value.lower()).strip()
    return normalized


def _sequence_token_confidence(
    token_text: str,
    prefix: str,
    suffix: str,
    prefix_norm: str,
    suffix_norm: str,
    token_index: int,
    total_matches: int,
) -> int:
    score = 0
    width = len(token_text)
    if width >= 4:
        score += 5
    elif width == 3:
        score += 4
    elif width == 2:
        score += 2
    else:
        score += 1

    if token_index == total_matches - 1:
        score += 2
    if not suffix_norm:
        score += 4
    if prefix and prefix[-1] in " _-.([":
        score += 1
    if token_index == 0:
        score += 1
    if _looks_like_sequence_prefix(prefix_norm):
        score += 2

    try:
        token_value = int(token_text)
    except Exception:
        token_value = -1

    if width == 4 and 1900 <= token_value <= 2100 and not _looks_like_sequence_prefix(prefix_norm):
        score -= 2
    if prefix_norm in {"v", "ver", "version"} or suffix_norm in {"v", "ver", "version"}:
        score -= 5

    return score


def _looks_like_sequence_prefix(prefix_norm: str) -> bool:
    if not prefix_norm:
        return False
    if prefix_norm in SEQUENCE_HINT_WORDS:
        return True
    return any(prefix_norm.endswith(f" {word}") for word in SEQUENCE_HINT_WORDS)


def _modal_pad_width(pad_width_counts: dict[int, int]) -> int:
    best_width = 0
    best_count = -1
    for width, count in pad_width_counts.items():
        if count > best_count or (count == best_count and width > best_width):
            best_width = width
            best_count = count
    return best_width


def _keeper_sort_key(
    candidate: DuplicateCandidate,
    ruleset: DuplicateRuleset,
    sequence_context: _SequenceContext,
) -> tuple[int, int, float, int, bool, tuple[str, str]]:
    sequence_score = (
        _sequence_priority_score(candidate.path, sequence_context)
        if ruleset.prefer_numbered_sequence
        else 0
    )
    pixel_score = candidate.pixel_count if ruleset.prefer_higher_resolution else 0
    quality_score = candidate.compression_quality_score if ruleset.prefer_less_lossy_compression else 0.0
    file_size_score = candidate.file_size if ruleset.prefer_larger_file_size else 0
    return (
        -sequence_score,
        -pixel_score,
        -quality_score,
        -file_size_score,
        _has_copy_marker(candidate.path),
        stable_path_sort_key(candidate.path),
    )


def _has_copy_marker(path: Path) -> bool:
    """Whether the filename ends in a copy marker such as "copy", "duplicate", or "(2)"."""
    return _strip_sequence_suffix_markers(path.stem.lower())[1]


def _describe_keeper_choice(
    keeper: DuplicateCandidate,
    others: list[DuplicateCandidate],
    ruleset: DuplicateRuleset,
    sequence_context: _SequenceContext,
) -> str:
    if not others:
        return "deterministic keeper"

    reasons: list[str] = []

    if ruleset.prefer_numbered_sequence:
        keeper_score = _sequence_priority_score(keeper.path, sequence_context)
        keeper_detail = sequence_context.scores.get(str(keeper.path))
        if any(
            keeper_score > _sequence_priority_score(other.path, sequence_context)
            for other in others
        ):
            if keeper_detail is not None and keeper_detail.adjacent_neighbor_count >= 1 and keeper_detail.distinct_number_count >= 3:
                reasons.append("part of a numbered run")
            elif keeper_detail is not None and keeper_detail.distinct_number_count >= 2:
                reasons.append("matches a consistent filename sequence")
            elif keeper_detail is not None and keeper_detail.same_number_variant_count > 0 and not keeper_detail.has_copy_marker:
                reasons.append("cleaner sequence-style name")

    if ruleset.prefer_higher_resolution:
        other_max = max(other.pixel_count for other in others)
        if keeper.pixel_count > other_max:
            reasons.append("higher resolution")

    if ruleset.prefer_less_lossy_compression:
        other_max = max(other.compression_quality_score for other in others)
        if keeper.compression_quality_score > other_max:
            reasons.append("less lossy compression")

    if ruleset.prefer_larger_file_size:
        other_max = max(other.file_size for other in others)
        if keeper.file_size > other_max:
            reasons.append("larger file size")

    if not reasons and not _has_copy_marker(keeper.path):
        # Only candidates level with the keeper on every rule are separated by their names.
        keeper_rank = _keeper_sort_key(keeper, ruleset, sequence_context)[:4]
        if any(
            _has_copy_marker(other.path)
            and _keeper_sort_key(other, ruleset, sequence_context)[:4] == keeper_rank
            for other in others
        ):
            reasons.append("name without a copy marker")

    if not reasons:
        return "stable lexical path order"
    return ", ".join(reasons)


def _sequence_priority_score(path: Path, sequence_context: _SequenceContext) -> int:
    detail = sequence_context.scores.get(str(path))
    if detail is None:
        return 0
    return detail.score
