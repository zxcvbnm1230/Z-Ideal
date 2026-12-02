"""Tests for deterministic, validated release ZIP bundles."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from phase7_package_release import create_archive, verify_archive
from phase7_release_manifest import ARTIFACT_STEMS, build_manifest


class ReleasePackageTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path]:
        binary_dir = root / "release"
        binary_dir.mkdir()
        for stem in ARTIFACT_STEMS:
            (binary_dir / stem).write_bytes(f"binary:{stem}".encode())
        manifest = binary_dir / "release-manifest.json"
        manifest.write_text(
            json.dumps(build_manifest("linux-x86_64", [binary_dir / stem for stem in ARTIFACT_STEMS])),
            encoding="utf-8",
        )
        return binary_dir, manifest

    def test_archive_is_deterministic_and_verifiable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary_dir, manifest = self._fixture(root)
            first = root / "first.zip"
            second = root / "second.zip"
            create_archive(binary_dir, manifest, "linux-x86_64", first)
            create_archive(binary_dir, manifest, "linux-x86_64", second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            verify_archive(first, binary_dir, manifest, "linux-x86_64")
            with zipfile.ZipFile(first) as archive:
                self.assertEqual(len(archive.namelist()), 6)
                self.assertIn("z-ideal-linux-x86_64/RELEASE-README.txt", archive.namelist())
                self.assertIn("z-ideal-linux-x86_64/phase7_release_manifest.py", archive.namelist())

    def test_archive_rejects_target_mismatch_and_existing_destination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary_dir, manifest = self._fixture(root)
            output = root / "bundle.zip"
            with self.assertRaisesRegex(ValueError, "does not match requested target"):
                create_archive(binary_dir, manifest, "windows-x86_64", output)
            create_archive(binary_dir, manifest, "linux-x86_64", output)
            with self.assertRaises(FileExistsError):
                create_archive(binary_dir, manifest, "linux-x86_64", output)

    def test_archive_verification_rejects_symlink_entries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary_dir, manifest = self._fixture(root)
            valid = root / "valid.zip"
            output = root / "unsafe.zip"
            create_archive(binary_dir, manifest, "linux-x86_64", valid)
            with zipfile.ZipFile(valid, "r") as original, zipfile.ZipFile(output, "w") as changed:
                for entry in original.infolist():
                    info = zipfile.ZipInfo(entry.filename, entry.date_time)
                    info.create_system = 3
                    payload = original.read(entry.filename)
                    if entry.filename.endswith("/z-ideal-export"):
                        info.external_attr = 0o120777 << 16
                        payload = "../outside"
                    else:
                        info.external_attr = entry.external_attr
                    changed.writestr(info, payload)
            with self.assertRaisesRegex(ValueError, "unsafe entry"):
                verify_archive(output, binary_dir, manifest, "linux-x86_64")

    def test_archive_verification_detects_modified_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary_dir, manifest = self._fixture(root)
            output = root / "bundle.zip"
            create_archive(binary_dir, manifest, "linux-x86_64", output)
            replacement = root / "replacement.zip"
            with zipfile.ZipFile(output, "r") as original, zipfile.ZipFile(replacement, "w") as changed:
                for entry in original.infolist():
                    payload = original.read(entry.filename)
                    if entry.filename.endswith("/z-ideal-export"):
                        payload = b"modified"
                    changed.writestr(entry, payload)
            with self.assertRaisesRegex(ValueError, "content differs"):
                verify_archive(replacement, binary_dir, manifest, "linux-x86_64")


if __name__ == "__main__":
    unittest.main()
