"""Tests for the deterministic release-artifact inventory."""

import hashlib
import json
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from phase7_release_manifest import build_manifest, verify_manifest


class ReleaseManifestTests(unittest.TestCase):
    def test_manifest_is_sorted_and_contains_sha256_and_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "runtime"
            second = root / "editor"
            first.write_bytes(b"runtime bytes")
            second.write_bytes(b"editor bytes")

            manifest = build_manifest("linux-x86_64", [first, second])

            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["target"], "linux-x86_64")
            artifacts = manifest["artifacts"]
            self.assertEqual([item["name"] for item in artifacts], ["editor", "runtime"])
            self.assertEqual(artifacts[1]["size_bytes"], len(b"runtime bytes"))
            self.assertEqual(
                artifacts[1]["sha256"],
                hashlib.sha256(b"runtime bytes").hexdigest(),
            )

    def test_manifest_verification_detects_modified_and_missing_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "runtime"
            artifact.write_bytes(b"runtime")
            manifest_path = root / "release-manifest.json"
            manifest_path.write_text(
                json.dumps(build_manifest("linux-x86_64", [artifact])),
                encoding="utf-8",
            )

            verify_manifest(manifest_path, root)
            artifact.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_manifest(manifest_path, root)
            artifact.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_manifest(manifest_path, root)

    def test_manifest_rejects_empty_target_and_empty_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "runtime"
            artifact.write_bytes(b"runtime")
            with self.assertRaises(ValueError):
                build_manifest("", [artifact])
            with self.assertRaises(ValueError):
                build_manifest("linux-x86_64", [])

    def test_manifest_rejects_symlink_and_non_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "runtime"
            artifact.write_bytes(b"runtime")
            symlink_metadata = SimpleNamespace(st_mode=stat.S_IFLNK)
            with patch.object(Path, "lstat", return_value=symlink_metadata):
                with self.assertRaises(ValueError):
                    build_manifest("linux-x86_64", [artifact])
            with self.assertRaises(ValueError):
                build_manifest("linux-x86_64", [root])

    def test_manifest_rejects_unsafe_names_and_unknown_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "runtime"
            artifact.write_bytes(b"runtime")
            manifest = build_manifest("linux-x86_64", [artifact])
            manifest["artifacts"][0]["name"] = "../runtime"
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsafe artifact name"):
                verify_manifest(path, root)
            manifest["artifacts"][0]["name"] = "runtime"
            manifest["extra"] = "not allowed"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown fields"):
                verify_manifest(path, root)


if __name__ == "__main__":
    unittest.main()
