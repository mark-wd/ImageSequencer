from __future__ import annotations

import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from main.core.services.duplicate_finder import (
    COMBINED_HASH_KEY_BITS,
    _HammingNeighborIndex,
    find_duplicate_groups,
)


def _clustered_keys(rng: random.Random, cluster_count: int, members_per_cluster: int) -> list[int]:
    """Random keys plus variants a few bit flips away, so every radius has true neighbors."""
    keys: list[int] = []
    for _ in range(cluster_count):
        center = rng.getrandbits(COMBINED_HASH_KEY_BITS)
        keys.append(center)
        for _ in range(members_per_cluster):
            variant = center
            for bit in rng.sample(range(COMBINED_HASH_KEY_BITS), rng.randint(0, 24)):
                variant ^= 1 << bit
            keys.append(variant)
    rng.shuffle(keys)
    return keys


def _make_directory_alias(target: Path, alias: Path) -> bool:
    """Create a second route to *target*; return False where the platform allows none."""
    try:
        os.symlink(target, alias, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if sys.platform.startswith("win"):
        import _winapi

        try:
            _winapi.CreateJunction(str(target), str(alias))
            return True
        except OSError:
            pass
    return False


class HammingNeighborIndexTests(unittest.TestCase):
    def test_query_returns_exactly_the_keys_within_the_radius(self) -> None:
        rng = random.Random(20240601)
        keys = _clustered_keys(rng, cluster_count=40, members_per_cluster=12)

        for max_distance in (0, 1, 6, 7, 12, 13, 14, 19, 21):
            with self.subTest(max_distance=max_distance):
                index = _HammingNeighborIndex(COMBINED_HASH_KEY_BITS, max_distance)
                for position, key in enumerate(keys):
                    expected = [
                        earlier
                        for earlier in range(position)
                        if (keys[earlier] ^ key).bit_count() <= max_distance
                    ]
                    self.assertEqual(sorted(index.query(key)), expected)
                    index.add(position, key)


class FileIdentityTests(unittest.TestCase):
    def test_one_file_listed_under_two_routes_is_not_its_own_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            folder = base / "photos"
            folder.mkdir()
            Image.new("RGB", (32, 32), (200, 40, 40)).save(folder / "only.png")
            Image.new("RGB", (32, 32), (200, 40, 40)).save(folder / "real copy.png")
            alias = base / "alias"
            if not _make_directory_alias(folder, alias):
                self.skipTest("directory aliases are unavailable on this platform")

            result = find_duplicate_groups(
                [folder / "only.png", folder / "real copy.png", alias / "only.png"],
                include_near_duplicates=False,
            )

            self.assertEqual(len(result.groups), 1)
            group = result.groups[0]
            self.assertEqual(
                {group.keeper_path, *group.duplicate_paths},
                {folder / "only.png", folder / "real copy.png"},
            )


if __name__ == "__main__":
    unittest.main()
