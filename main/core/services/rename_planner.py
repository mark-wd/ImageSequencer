"""Rename planning and validation logic."""

from __future__ import annotations

from ..models import ImageItem, RenamePlanEntry
from ..path_utils import normalized_path_key


# Windows file-name rules, enforced on every platform so a renamed folder stays valid when it
# is copied to another system.
FORBIDDEN_NAME_CHARACTERS = frozenset('<>:"/\\|?*') | frozenset(chr(code) for code in range(32))
RESERVED_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{number}" for number in range(1, 10)}
    | {f"LPT{number}" for number in range(1, 10)}
)


def build_rename_plan(
    sequence: list[ImageItem],
    base_name: str,
    start_from: int = 1,
    increment: int = 1,
    leading_zeros: int = 3,
    separator: str = " ",
) -> list[RenamePlanEntry]:
    """Build a sequential rename plan from an ordered image sequence."""
    normalized_base = (base_name or "Image").strip() or "Image"
    safe_increment = max(1, increment)
    safe_zeros = max(1, min(8, leading_zeros))

    plan: list[RenamePlanEntry] = []
    for i, item in enumerate(sequence):
        number = start_from + (i * safe_increment)
        number_text = str(number).zfill(safe_zeros)
        target_name = f"{normalized_base}{separator}{number_text}.{item.extension}"
        target_path = item.path.parent / target_name
        plan.append(
            RenamePlanEntry(
                source_path=item.path,
                target_path=target_path,
                order_index=i,
            )
        )

    return plan


def validate_rename_plan(plan: list[RenamePlanEntry]) -> list[str]:
    """Validate conflicts for a rename plan.

    Returns a list of human-readable conflicts. Empty list means valid.
    """
    errors: list[str] = []
    if not plan:
        return ["Plan is empty."]

    source_set = {normalized_path_key(entry.source_path) for entry in plan}
    seen_targets: set[str] = set()
    outside_folder: list[RenamePlanEntry] = []
    invalid_names: list[RenamePlanEntry] = []

    for entry in plan:
        # A rename only changes a file's name, so a target outside the source folder means a
        # path separator or drive prefix leaked into the generated name.
        if normalized_path_key(entry.target_path.parent) != normalized_path_key(entry.source_path.parent):
            outside_folder.append(entry)
            continue
        if not is_valid_file_name(entry.target_path.name):
            invalid_names.append(entry)
            continue

        target_key = normalized_path_key(entry.target_path)

        if target_key in seen_targets:
            errors.append(f"Duplicate target name: {entry.target_path.name}")
        else:
            seen_targets.add(target_key)

        if entry.target_path.exists() and target_key not in source_set:
            errors.append(f"Target already exists: {entry.target_path}")

    if outside_folder:
        errors.append(
            "Target would leave its folder: "
            + _describe_first(outside_folder, str(outside_folder[0].target_path))
        )
    if invalid_names:
        errors.append(
            "Target name is not a valid file name: "
            + _describe_first(invalid_names, invalid_names[0].target_path.name)
        )

    return sorted(set(errors))


def is_valid_file_name(name: str) -> bool:
    """Return whether *name* is a single file name that Windows accepts."""
    if not name or any(character in FORBIDDEN_NAME_CHARACTERS for character in name):
        return False
    if name != name.rstrip(" ."):
        return False
    # Windows reserves device names even with an extension, such as "NUL.jpg".
    return name.split(".", 1)[0].rstrip(" ").upper() not in RESERVED_DEVICE_NAMES


def _describe_first(entries: list[RenamePlanEntry], first: str) -> str:
    remaining = len(entries) - 1
    return f"{first} (and {remaining} more)" if remaining else first
