"""Best-effort base-name guessing for rename suggestions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Sequence


DEFAULT_FALLBACK = "Image"
MAX_IMAGE_SAMPLES = 200
GENERIC_EDGE_TOKENS = {
    "img",
    "image",
    "images",
    "photo",
    "photos",
    "pic",
    "pics",
    "picture",
    "pictures",
    "dsc",
    "scan",
    "scans",
    "frame",
    "frames",
    "shot",
    "shots",
    "capture",
    "captures",
    "still",
    "stills",
    "untitled",
}
TRAILING_NOISE_TOKENS = {
    "copy",
    "duplicate",
    "edited",
    "edit",
    "final",
    "export",
    "exported",
    "filtered",
    "adjusted",
    "retouch",
    "retouched",
    "cropped",
    "small",
    "large",
    "orig",
    "original",
}
WEAK_CANDIDATES = {
    "file",
    "files",
    "folder",
    "images",
    "misc",
    "new",
    "stuff",
    "untitled",
}

URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
DOMAIN_PATTERN = re.compile(
    r"\b(?:www\.)?[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+\b",
    re.IGNORECASE,
)
BRACKETED_NOISE_PATTERN = re.compile(
    r"[\[\(\{<][^\]\)\}>]*(?:https?://|www\.|(?:[a-z0-9-]+\.)+[a-z]{2,})[^\]\)\}>]*[\]\)\}>]",
    re.IGNORECASE,
)
DIMENSIONS_PATTERN = re.compile(r"\b\d{2,5}\s*[xX]\s*\d{2,5}\b")
VERSION_TOKEN_PATTERN = re.compile(r"^(?:v|ver)\d+$", re.IGNORECASE)


@dataclass(frozen=True)
class _GuessCandidate:
    text: str
    key: str
    tokens: tuple[str, ...]
    normalized_tokens: tuple[str, ...]


def guess_base_name(
    folder: Path | str,
    image_paths: Sequence[Path],
    fallback: str = DEFAULT_FALLBACK,
) -> str:
    """Return a conservative guessed base name from folder and image names."""
    safe_fallback = (fallback or DEFAULT_FALLBACK).strip() or DEFAULT_FALLBACK
    folder_name = folder.name if isinstance(folder, Path) else Path(str(folder)).name

    folder_candidate = _candidate_from_text(folder_name)
    image_candidates = [
        candidate
        for path in list(image_paths)[:MAX_IMAGE_SAMPLES]
        if (candidate := _candidate_from_text(path.stem)) is not None
        and not _is_low_value_candidate(candidate)
    ]

    shared_image_candidate = _best_shared_image_candidate(image_candidates)
    if shared_image_candidate is not None:
        return shared_image_candidate.text

    if folder_candidate is not None and not _is_low_value_candidate(folder_candidate):
        return folder_candidate.text

    if image_candidates:
        best_image_candidate = max(image_candidates, key=_candidate_sort_key)
        return best_image_candidate.text

    if folder_candidate is not None:
        return folder_candidate.text

    return safe_fallback


def _best_shared_image_candidate(
    candidates: Sequence[_GuessCandidate],
) -> _GuessCandidate | None:
    if len(candidates) < 2:
        return None

    support_threshold = max(2, math.ceil(len(candidates) * 0.5))
    prefix_support: Counter[str] = Counter()
    prefix_display: dict[str, str] = {}

    for candidate in candidates:
        for prefix_length in range(1, len(candidate.tokens) + 1):
            prefix_key = " ".join(candidate.normalized_tokens[:prefix_length])
            prefix_text = " ".join(candidate.tokens[:prefix_length])
            prefix_support[prefix_key] += 1
            prefix_display.setdefault(prefix_key, prefix_text)

    best_candidate: _GuessCandidate | None = None
    best_rank: tuple[int, int, int] | None = None
    for prefix_key, support in prefix_support.items():
        if support < support_threshold:
            continue

        candidate = _candidate_from_text(prefix_display[prefix_key])
        if candidate is None or _is_low_value_candidate(candidate):
            continue

        rank = (len(candidate.tokens), support, len(candidate.text))
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_candidate = candidate

    return best_candidate


def _candidate_sort_key(candidate: _GuessCandidate) -> tuple[int, int]:
    return (len(candidate.tokens), len(candidate.text))


def _candidate_from_text(raw_text: str) -> _GuessCandidate | None:
    cleaned = _clean_text(raw_text)
    if not cleaned:
        return None

    tokens = tuple(cleaned.split())
    normalized_tokens = tuple(token.casefold() for token in tokens)
    return _GuessCandidate(
        text=cleaned,
        key=" ".join(normalized_tokens),
        tokens=tokens,
        normalized_tokens=normalized_tokens,
    )


def _clean_text(raw_text: str) -> str:
    text = str(raw_text or "").strip()
    if not text:
        return ""

    text = BRACKETED_NOISE_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    text = DOMAIN_PATTERN.sub(" ", text)
    text = DIMENSIONS_PATTERN.sub(" ", text)
    text = re.sub(r"[\[\]\(\)\{\}<>]+", " ", text)
    text = re.sub(r"[_\-.]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""

    raw_tokens = text.split()
    has_alpha_token = any(_contains_letter(token) for token in raw_tokens)
    filtered_tokens: list[str] = []
    for index, token in enumerate(raw_tokens):
        if DOMAIN_PATTERN.fullmatch(token) or URL_PATTERN.fullmatch(token):
            continue
        if token.isdigit():
            if len(token) >= 4:
                continue
            if has_alpha_token and index == len(raw_tokens) - 1 and len(token) >= 2:
                continue
        if VERSION_TOKEN_PATTERN.fullmatch(token):
            continue
        filtered_tokens.append(token)

    while len(filtered_tokens) > 1:
        first = filtered_tokens[0].casefold()
        if first not in GENERIC_EDGE_TOKENS:
            break
        filtered_tokens.pop(0)

    while filtered_tokens:
        last = filtered_tokens[-1].casefold()
        if last in TRAILING_NOISE_TOKENS or VERSION_TOKEN_PATTERN.fullmatch(filtered_tokens[-1]):
            filtered_tokens.pop()
            continue
        if len(filtered_tokens) > 1 and last in GENERIC_EDGE_TOKENS:
            filtered_tokens.pop()
            continue
        if len(filtered_tokens) > 1 and filtered_tokens[-1].isdigit() and len(filtered_tokens[-1]) >= 2:
            filtered_tokens.pop()
            continue
        break

    cleaned = " ".join(filtered_tokens).strip(" _-.")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or not _contains_letter(cleaned):
        return ""

    if cleaned.islower():
        cleaned = cleaned[:1].upper() + cleaned[1:]
    return cleaned


def _is_low_value_candidate(candidate: _GuessCandidate) -> bool:
    if not candidate.text:
        return True
    if len(candidate.text) <= 2:
        return True
    if candidate.key in WEAK_CANDIDATES:
        return True
    if len(candidate.tokens) == 1 and candidate.normalized_tokens[0] in GENERIC_EDGE_TOKENS:
        return True
    return False


def _contains_letter(value: str) -> bool:
    return any(char.isalpha() for char in str(value or ""))