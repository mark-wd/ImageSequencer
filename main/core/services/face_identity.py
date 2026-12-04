"""Find the faces in an image and describe each so the same person can be recognized again.

YuNet locates faces and SFace describes them. When OpenCV or the models are unavailable, the sorter falls back to color matching. Face landmarks also anchor a local color sample for sequencing portraits across changes in framing.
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


FACE_EXTRACTOR_VERSION = "yunet-2023mar-sface-2021dec-v2"
DETECTOR_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"
# Longer side, in pixels, of the image handed to the detector.
FACE_ANALYSIS_SIZE = 1280
MIN_DETECTION_SCORE = 0.7
# Shorter side of the smallest face worth describing, in analysis pixels.
MIN_FACE_PIXELS = 20
# An upright detection at least this confident is kept without trying the image turned.
CONFIDENT_UPRIGHT_SCORE = 0.9
# Average cosine similarity at which two sets of SFace descriptions are taken to show the
# same person. Snapshots of one person in changing light and pose match less closely than
# the 0.363 customary for comparing two good portraits.
SAME_PERSON_SIMILARITY = 0.30
_EMBEDDING_DECIMALS = 4
# Scale used for local color sampling.
_SKIN_ANALYSIS_SCALE = 0.5
# Part of the face box, as (left, top, right, bottom) shares, that shows skin on most faces.
_FACE_SKIN_PATCH = (0.25, 0.30, 0.75, 0.80)
# Largest distance in CIELAB chroma from the face's skin tone at which a pixel still counts
# as skin, before the face's own variation is added.
SKIN_TONE_TOLERANCE = 8.0
# Skin in shadow keeps its tone; anything darker than this share of the face's lightness
# does not carry a readable one.
MIN_SKIN_LIGHTNESS_SHARE = 0.35
# The torso, in face sizes: where it starts and ends below the middle of the face, and how
# wide it is.
TORSO_START = 0.6
TORSO_END = 3.5
TORSO_WIDTH = 2.0
_MIN_TORSO_PIXELS = 50

RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")


@dataclass(frozen=True)
class FaceDescription:
    # Shorter side of the face as a share of the image's longer side.
    size: float
    # Unit-length identity vector; the dot product of two is their cosine similarity.
    embedding: tuple[float, ...]
    # Fraction of the sample region below the face that matches its skin tone.
    face_tone_share: float | None = None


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
        self._cv2 = cv2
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
            reduced = self._cv2.resize(
                best_pixels,
                None,
                fx=_SKIN_ANALYSIS_SCALE,
                fy=_SKIN_ANALYSIS_SCALE,
                interpolation=self._cv2.INTER_AREA,
            )
            lab = self._cv2.cvtColor(reduced, self._cv2.COLOR_BGR2LAB).astype(numpy.float32)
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
                        face_tone_share=self._face_tone_share(lab, face * _SKIN_ANALYSIS_SCALE),
                    )
                )
        return tuple(descriptions)

    def _face_tone_share(self, lab, face) -> float | None:
        """Measure the fraction of the region below *face* that matches its sampled chroma.

        *lab* is the image in CIELAB and *face* a detection in its coordinates: the box,
        then both eyes, the nose, and both corners of the mouth.
        """
        numpy = self._numpy
        height, width = lab.shape[:2]
        left, top, face_width, face_height = (float(value) for value in face[:4])
        patch_left, patch_top, patch_right, patch_bottom = _FACE_SKIN_PATCH
        patch = lab[
            max(0, int(top + (patch_top * face_height))) : int(top + (patch_bottom * face_height)),
            max(0, int(left + (patch_left * face_width))) : int(left + (patch_right * face_width)),
        ].reshape(-1, 3)
        if len(patch) < 9:
            return None
        tone = numpy.median(patch, axis=0)
        variation = float(numpy.median(numpy.abs(patch[:, 1:] - tone[1:]), axis=0).mean())

        # The line from between the eyes to the mouth points down the body, however the
        # head or the camera is turned.
        eyes = numpy.array([face[4] + face[6], face[5] + face[7]], dtype=float) / 2.0
        mouth = numpy.array([face[10] + face[12], face[11] + face[13]], dtype=float) / 2.0
        down = mouth - eyes
        length = float(numpy.hypot(down[0], down[1]))
        if length <= 0.0:
            return None
        down /= length
        size = max(face_width, face_height)
        center = numpy.array([left + (face_width / 2.0), top + (face_height / 2.0)])
        reach = (TORSO_END * size) + (TORSO_WIDTH * size)
        first_row = max(0, int(center[1] - reach))
        last_row = min(height, int(center[1] + reach) + 1)
        first_column = max(0, int(center[0] - reach))
        last_column = min(width, int(center[0] + reach) + 1)
        if first_row >= last_row or first_column >= last_column:
            return None
        rows, columns = numpy.mgrid[first_row:last_row, first_column:last_column]
        offset_x = columns - center[0]
        offset_y = rows - center[1]
        along = (offset_x * down[0]) + (offset_y * down[1])
        across = (offset_y * down[0]) - (offset_x * down[1])
        torso = (
            (along >= TORSO_START * size)
            & (along <= TORSO_END * size)
            & (numpy.abs(across) <= TORSO_WIDTH * size / 2.0)
        )
        torso_pixels = int(torso.sum())
        if torso_pixels < _MIN_TORSO_PIXELS:
            return None
        region = lab[first_row:last_row, first_column:last_column]
        skin = (
            numpy.hypot(region[:, :, 1] - tone[1], region[:, :, 2] - tone[2])
            <= SKIN_TONE_TOLERANCE + (2.0 * variation)
        ) & (region[:, :, 0] >= MIN_SKIN_LIGHTNESS_SHARE * tone[0])
        return round(float((skin & torso).sum()) / torso_pixels, 4)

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
    return [
        {"size": face.size, "embedding": face.embedding, "face_tone_share": face.face_tone_share}
        for face in faces
    ]


def faces_from_payload(payload: Sequence[dict[str, object]]) -> tuple[FaceDescription, ...]:
    faces = []
    for item in payload:
        share = item["face_tone_share"] if "face_tone_share" in item else item["bare_skin"]
        faces.append(
            FaceDescription(
                size=float(item["size"]),
                embedding=tuple(float(value) for value in item["embedding"]),
                face_tone_share=None if share is None else float(share),
            )
        )
    return tuple(faces)
