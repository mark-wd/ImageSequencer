"""Best-effort local cache for Automatic Sorting's deterministic visual features."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sqlite3

from .automatic_sorting import (
    EXTRACTOR_VERSION,
    ImageGroupingFeatures,
    extract_image_grouping_features,
)


# Writes are committed in batches because each commit waits for a disk flush; entries not yet
# committed are only lost if the process ends without close().
CACHE_COMMIT_INTERVAL = 64


class CachedImageFeatureProvider:
    """Callable feature provider that falls back cleanly when caching is unavailable."""

    def __init__(self, database_path: Path) -> None:
        self._connection: sqlite3.Connection | None = None
        self._pending_writes = 0
        try:
            database_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(str(database_path))
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS image_features (
                    path TEXT PRIMARY KEY,
                    file_size INTEGER NOT NULL,
                    modified_ns INTEGER NOT NULL,
                    extractor_version TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            self._connection.commit()
        except (OSError, sqlite3.Error):
            self.close()

    def __call__(self, path: Path) -> ImageGroupingFeatures:
        stat = path.stat()
        cached = self._read(path, stat.st_size, stat.st_mtime_ns)
        if cached is not None:
            return cached

        features = extract_image_grouping_features(path)
        self._write(features, stat.st_size, stat.st_mtime_ns)
        return features

    def close(self) -> None:
        connection = self._connection
        self._connection = None
        if connection is not None:
            try:
                if self._pending_writes:
                    connection.commit()
            except sqlite3.Error:
                pass
            self._pending_writes = 0
            try:
                connection.close()
            except sqlite3.Error:
                pass

    def _read(
        self,
        path: Path,
        file_size: int,
        modified_ns: int,
    ) -> ImageGroupingFeatures | None:
        if self._connection is None:
            return None
        try:
            row = self._connection.execute(
                """
                SELECT payload FROM image_features
                WHERE path = ? AND file_size = ? AND modified_ns = ? AND extractor_version = ?
                """,
                (str(path), file_size, modified_ns, EXTRACTOR_VERSION),
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(str(row[0]))
            return _features_from_payload(path, payload)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, sqlite3.Error):
            return None

    def _write(self, features: ImageGroupingFeatures, file_size: int, modified_ns: int) -> None:
        if self._connection is None:
            return
        payload = json.dumps(_features_to_payload(features), separators=(",", ":"))
        try:
            self._connection.execute(
                """
                INSERT OR REPLACE INTO image_features
                    (path, file_size, modified_ns, extractor_version, payload)
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(features.path), file_size, modified_ns, EXTRACTOR_VERSION, payload),
            )
            self._pending_writes += 1
            if self._pending_writes >= CACHE_COMMIT_INTERVAL:
                self._connection.commit()
                self._pending_writes = 0
        except sqlite3.Error:
            # Cache writes are an optimization and must never fail the grouping operation.
            return


def _features_to_payload(features: ImageGroupingFeatures) -> dict[str, object]:
    return {
        "color_histogram": features.color_histogram,
        "spatial_rgb": features.spatial_rgb,
        "spatial_luma": features.spatial_luma,
        "content_profile": features.content_profile,
        "edge_density": features.edge_density,
        "aspect_ratio": features.aspect_ratio,
        "tone_chroma": features.tone_chroma,
        "tone_strength": features.tone_strength,
        "captured_at": features.captured_at,
        "gps": features.gps,
        "filename_family": features.filename_family,
        "subject_sample": base64.b64encode(features.subject_sample).decode("ascii"),
        "color_signature": features.color_signature,
    }


def _features_from_payload(path: Path, payload: dict[str, object]) -> ImageGroupingFeatures:
    raw_gps = payload.get("gps")
    gps = None if raw_gps is None else tuple(float(value) for value in raw_gps)
    if gps is not None and len(gps) != 2:
        raise ValueError("Invalid cached GPS coordinates")
    tone_chroma = tuple(float(value) for value in payload["tone_chroma"])
    if len(tone_chroma) != 2:
        raise ValueError("Invalid cached tone coordinates")
    return ImageGroupingFeatures(
        path=path,
        color_histogram=tuple(float(value) for value in payload["color_histogram"]),
        spatial_rgb=tuple(float(value) for value in payload["spatial_rgb"]),
        spatial_luma=tuple(float(value) for value in payload["spatial_luma"]),
        content_profile=tuple(float(value) for value in payload["content_profile"]),
        edge_density=float(payload["edge_density"]),
        aspect_ratio=float(payload["aspect_ratio"]),
        tone_chroma=tone_chroma,
        tone_strength=float(payload["tone_strength"]),
        captured_at=(
            None if payload.get("captured_at") is None else float(payload["captured_at"])
        ),
        gps=gps,
        filename_family=str(payload.get("filename_family", "")),
        subject_sample=base64.b64decode(str(payload["subject_sample"]), validate=True),
        color_signature=tuple(float(value) for value in payload["color_signature"]),
    )
