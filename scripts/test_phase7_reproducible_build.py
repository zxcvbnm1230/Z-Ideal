"""Tests for independent, byte-for-byte release build verification."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from phase7_reproducible_build import (
    ARTIFACT_STEMS,
    artifact_hashes,
    compare_builds,
    reproducible_release_build,
    run_clean_build,
)


class ReproducibleBuildTests(unittest.TestCase):
    def _release_directory(self, root: Path, payload_suffix: str = "") -> Path:
        directory = root / "release"
        directory.mkdir(parents=True)
        for stem in ARTIFACT_STEMS:
            (directory / stem).write_bytes(f"{stem}{payload_suffix}".encode())
        return directory

    def test_clean_build_matches_all_three_baseline_executables(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self._release_directory(root / "first")
            second = self._release_directory(root / "second")
            hashes = compare_builds(first, second, "")
            self.assertEqual(set(hashes), set(artifact_hashes(first, "")))
            self.assertEqual(len(hashes), 3)

    def test_comparison_reports_non_identical_executable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self._release_directory(root / "first")
            second = self._release_directory(root / "second", "-different")
            with self.assertRaisesRegex(ValueError, "not byte-identical"):
                compare_builds(first, second, "")

    def test_comparison_rejects_missing_or_symlink_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self._release_directory(root / "first")
            second = self._release_directory(root / "second")
            (second / ARTIFACT_STEMS[0]).unlink()
            with self.assertRaisesRegex(ValueError, "regular executable"):
                compare_builds(first, second, "")

    def test_release_build_refuses_to_overwrite_existing_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "workspace"
            output = root / "output"
            workspace.mkdir()
            output.mkdir()
            executable_suffix = ".exe" if os.name == "nt" else ""
            existing = output / f"{ARTIFACT_STEMS[0]}{executable_suffix}"
            existing.write_bytes(b"preserve")
            baseline = root / "baseline"
            baseline.mkdir()
            with self.assertRaises(FileExistsError):
                reproducible_release_build(workspace, baseline, output)
            self.assertEqual(existing.read_bytes(), b"preserve")

    def test_clean_build_cleans_and_rebuilds_locked_packages_in_same_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "isolated-target"
            environment = {"PATH": "test-path"}
            with patch("phase7_reproducible_build.subprocess.run") as run:
                run_clean_build(root, target, environment, "cargo-test")
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args_list[0].args[0], ["cargo-test", "clean"])
            command = run.call_args_list[1].args[0]
            self.assertEqual(command[:4], ["cargo-test", "build", "--locked", "--release"])
            self.assertEqual(command.count("-p"), 3)
            build_environment = run.call_args_list[1].kwargs["env"]
            self.assertEqual(build_environment["CARGO_TARGET_DIR"], str(target.resolve()))
            self.assertNotIn("CARGO_TARGET_DIR", environment)


if __name__ == "__main__":
    unittest.main()
