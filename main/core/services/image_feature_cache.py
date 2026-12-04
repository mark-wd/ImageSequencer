"""Best-effort local cache for Automatic Sorting's deterministic visual features."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import sqlite3

from .automatic_sorting import (
    EXTRACTOR_VERSION,
    ImageGroupingFeatures,
    extract_image_grouping_features,
)
from .face_identity import (
    FACE_EXTRACTOR_VERSION,
    FaceDescription,
    describe_faces,
    faces_from_payload,
    faces_to_payload,
)


# Writes are committed in batches because each commit waits for a disk flush; entries not yet
# committed are only lost if the process ends without close().
CACHE_COMMIT_INTERVAL = 64
_FEATURES_TABLE = "image_features"
_FACES_TABLE = "image_faces"


class CachedImageFeatureProvider:
    """Callable feature provider that falls back cleanly when caching is unavailable."""

    def __init__(self, database_path: Path) -> None:
        self._connection: sqlite3.Connection | None = None
        self._pending_writes = 0
        try:
            database_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(str(database_path))
            for table in (_FEATURES_TABLE, _FACES_TABLE):
                self._connection.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {table} (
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
        payload = self._read(_FEATURES_TABLE, EXTRACTOR_VERSION, path, stat)
        if payload is not None:
            try:
                return _features_from_payload(path, payload)
            except (KeyError, TypeError, ValueError):
                pass

        features = extract_image_grouping_features(path)
        self._write(_FEATURES_TABLE, EXTRACTOR_VERSION, path, stat, _features_to_payload(features))
        return features

    def faces(self, path: Path) -> tuple[FaceDescription, ...] | None:
        """Return the faces described in the image, or None when faces cannot be read."""
        stat = path.stat()
        payload = self._read(_FACES_TABLE, FACE_EXTRACTOR_VERSION, path, stat)
        if payload is not None:
            try:
                return faces_from_payload(payload)
            except (KeyError, TypeError, ValueError):
                pass

        faces = describe_faces(path)
        if faces is not None:
            self._write(_FACES_TABLE, FACE_EXTRACTOR_VERSION, path, stat, faces_to_payload(faces))
        return faces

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

    def _read(self, table: str, version: str, path: Path, stat: os.stat_result):
        if self._connection is None:
            return None
        try:
            row = self._connection.execute(
                f"""
                SELECT payload FROM {table}
                WHERE path = ? AND file_size = ? AND modified_ns = ? AND extractor_version = ?
                """,
                (str(path), stat.st_size, stat.st_mtime_ns, version),
            ).fetchone()
            if row is None:
                return None
            return json.loads(str(row[0]))
        except (json.JSONDecodeError, sqlite3.Error):
            return None

    def _write(
        self,
        table: str,
        version: str,
        path: Path,
        stat: os.stat_result,
        payload: object,
    ) -> None:
        if self._connection is None:
            return
        try:
            self._connection.execute(
                f"""
                INSERT OR REPLACE INTO {table}
                    (path, file_size, modified_ns, extractor_version, payload)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(path),
                    stat.st_size,
                    stat.st_mtime_ns,
                    version,
                    json.dumps(payload, separators=(",", ":")),
                ),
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
