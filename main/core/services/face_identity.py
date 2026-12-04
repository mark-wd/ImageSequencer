"""Find the faces in an image and describe each so the same person can be recognized again.

YuNet locates faces and SFace describes them. When OpenCV or the models are unavailable, the sorter falls back to color matching.
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import mul
from pathlib import Path
import threading
from typing import Sequence

from PIL import Image

from ..app_paths import face_models_dir
from .image_preview import open_oriented_preview


FACE_EXTRACTOR_VERSION = "yunet-2023mar-sface-2021dec-v1"
DETECTOR_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"
# Longer side, in pixels, of the image handed to the detector.
FACE_ANALYSIS_SIZE = 1280
MIN_DETECTION_SCORE = 0.7
# Shorter side of the smallest face worth describing, in analysis pixels.
MIN_FACE_PIXELS = 20
# An upright detection at least this confident is kept without trying the image turned.
CONFIDENT_UPRIGHT_SCORE = 0.9
# Cosine similarity at which SFace descriptions are taken to show the same person.
SAME_PERSON_SIMILARITY = 0.363
_EMBEDDING_DECIMALS = 4

RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")


@dataclass(frozen=True)
class FaceDescription:
    # Shorter side of the face as a share of the image's longer side.
    size: float
    # Unit-length identity vector; the dot product of two is their cosine similarity.
    embedding: tuple[float, ...]


def face_similarity(left: FaceDescription, right: FaceDescription) -> float:
    return sum(map(mul, left.embedding, right.embedding))


def describe_faces(path: Path) -> tuple[FaceDescription, ...] | None:
    """Return a description of each face found in the image, or None when faces cannot be read.

    If the upright detection is uncertain, try quarter turns and keep the clearest result.
    """
    engine = _engine()
    if engine is None:
        return None
    return engine.describe(path)


class _FaceEngine:
    def __init__(self, cv2, numpy, detector_model: bytes, recognizer_model: bytes) -> None:
        self._numpy = numpy
        empty = numpy.empty(0, dtype=numpy.uint8)
        self._detector = cv2.FaceDetectorYN.create(
            "onnx",
            numpy.frombuffer(detector_model, dtype=numpy.uint8),
            empty,
            (320, 320),
            MIN_DETECTION_SCORE,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(
            "onnx",
            numpy.frombuffer(recognizer_model, dtype=numpy.uint8),
            empty,
        )
        # The detector and recognizer keep per-call state, so one image is analyzed at a time.
        self._lock = threading.Lock()

    def describe(self, path: Path) -> tuple[FaceDescription, ...]:
        numpy = self._numpy
        with Image.open(path) as source:
            preview, _size = open_oriented_preview(source, (FACE_ANALYSIS_SIZE, FACE_ANALYSIS_SIZE))
            image = preview.convert("RGB")
        image.thumbnail((FACE_ANALYSIS_SIZE, FACE_ANALYSIS_SIZE), RESAMPLE_BILINEAR)
        upright = numpy.ascontiguousarray(numpy.asarray(image)[:, :, ::-1])
        longer_side = max(upright.shape[:2])

        with self._lock:
            best_score = 0.0
            best_pixels = upright
            best_faces: list = []
            for quarter_turns in range(4):
                pixels = upright
                if quarter_turns:
                    pixels = numpy.ascontiguousarray(numpy.rot90(upright, quarter_turns))
                faces = self._detect(pixels)
                score = max((float(face[-1]) for face in faces), default=0.0)
                if score > best_score:
                    best_score, best_pixels, best_faces = score, pixels, faces
                if best_score >= CONFIDENT_UPRIGHT_SCORE and not quarter_turns:
                    break

            descriptions = []
            for face in best_faces:
                aligned = self._recognizer.alignCrop(best_pixels, face)
                embedding = self._recognizer.feature(aligned).flatten()
                length = float(numpy.linalg.norm(embedding))
                if length <= 0.0:
                    continue
                descriptions.append(
                    FaceDescription(
                        size=round(float(min(face[2], face[3])) / longer_side, 4),
                        embedding=tuple(
                            round(float(value) / length, _EMBEDDING_DECIMALS)
                            for value in embedding
                        ),
                    )
                )
        return tuple(descriptions)

    def _detect(self, pixels) -> list:
        self._detector.setInputSize((pixels.shape[1], pixels.shape[0]))
        _status, found = self._detector.detect(pixels)
        if found is None:
            return []
        return [
            face
            for face in found
            if face[-1] >= MIN_DETECTION_SCORE and min(face[2], face[3]) >= MIN_FACE_PIXELS
        ]


_engine_lock = threading.Lock()
_engine_instance: _FaceEngine | None = None
_engine_loaded = False


def _engine() -> _FaceEngine | None:
    global _engine_instance, _engine_loaded
    with _engine_lock:
        if not _engine_loaded:
            _engine_loaded = True
            _engine_instance = _load_engine(face_models_dir())
        return _engine_instance


def _load_engine(models_dir: Path) -> _FaceEngine | None:
    try:
        import cv2
        import numpy

        # The models are passed as bytes because OpenCV cannot open every path Windows allows.
        return _FaceEngine(
            cv2,
            numpy,
            (models_dir / DETECTOR_MODEL_FILENAME).read_bytes(),
            (models_dir / RECOGNIZER_MODEL_FILENAME).read_bytes(),
        )
    except Exception:
        # A missing or incompatible OpenCV, or missing models, only turns face reading off.
        return None


def faces_to_payload(faces: Sequence[FaceDescription]) -> list[dict[str, object]]:
    return [{"size": face.size, "embedding": face.embedding} for face in faces]


def faces_from_payload(payload: Sequence[dict[str, object]]) -> tuple[FaceDescription, ...]:
    return tuple(
        FaceDescription(
            size=float(item["size"]),
            embedding=tuple(float(value) for value in item["embedding"]),
        )
        for item in payload
    )
