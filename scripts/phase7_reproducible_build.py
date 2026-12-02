#!/usr/bin/env python3
"""Compare a release build with a full clean dependency rebuild and publish verified binaries."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ARTIFACT_STEMS = ("z-ideal-editor-app", "z-ideal-runtime-app", "z-ideal-export")
PACKAGES = ("z-ideal-editor-app", "z-ideal-runtime-app", "z-ideal-export")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_hashes(directory: Path, executable_suffix: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for stem in ARTIFACT_STEMS:
        path = directory / f"{stem}{executable_suffix}"
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"release build did not produce a regular executable: {path}")
        hashes[path.name] = sha256_file(path)
    return hashes


def compare_builds(baseline: Path, clean_build: Path, executable_suffix: str) -> dict[str, str]:
    baseline_hashes = artifact_hashes(baseline, executable_suffix)
    clean_hashes = artifact_hashes(clean_build, executable_suffix)
    mismatches = [name for name in baseline_hashes if baseline_hashes[name] != clean_hashes[name]]
    if mismatches:
        details = "; ".join(
            f"{name}: baseline={baseline_hashes[name]} clean={clean_hashes[name]}"
            for name in mismatches
        )
        raise ValueError(f"clean release build is not byte-identical to baseline: {details}")
    return clean_hashes


def commit_timestamp(workspace_root: Path) -> str:
    result = subprocess.run(
        ["git", "log", "-1", "--format=%ct", "HEAD"],
        cwd=workspace_root,
        check=True,
        capture_output=True,
        text=True,
    )
    timestamp = result.stdout.strip()
    if not timestamp.isdecimal():
        raise ValueError("could not determine the checked-out commit timestamp")
    return timestamp


def run_clean_build(
    workspace_root: Path,
    target_directory: Path,
    environment: dict[str, str],
    cargo: str,
) -> None:
    build_environment = environment.copy()
    build_environment["CARGO_TARGET_DIR"] = str(target_directory.resolve())
    print("Removing cached Cargo outputs before the independent build", flush=True)
    subprocess.run([cargo, "clean"], cwd=workspace_root, env=build_environment, check=True)
    command = [cargo, "build", "--locked", "--release"]
    for package in PACKAGES:
        command.extend(("-p", package))
    print(f"Running full clean dependency build in {target_directory}", flush=True)
    subprocess.run(command, cwd=workspace_root, env=build_environment, check=True)


def reproducible_release_build(
    workspace_root: Path,
    baseline_directory: Path,
    output_directory: Path,
    cargo: str = "cargo",
) -> dict[str, str]:
    workspace_root = workspace_root.resolve(strict=True)
    baseline_directory = baseline_directory.resolve(strict=True)
    if not baseline_directory.is_dir():
        raise ValueError(f"baseline directory is not a directory: {baseline_directory}")
    target_directory = baseline_directory.parent
    output_directory.mkdir(parents=True, exist_ok=True)
    output_directory = output_directory.resolve(strict=True)
    if not output_directory.is_dir():
        raise ValueError(f"output directory is not a directory: {output_directory}")

    suffix = ".exe" if os.name == "nt" else ""
    protected_outputs = [output_directory / f"{stem}{suffix}" for stem in ARTIFACT_STEMS]
    existing = [path for path in protected_outputs if path.exists() or path.is_symlink()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite release executables: " + ", ".join(map(str, existing))
        )

    environment = os.environ.copy()
    environment.update(
        {
            "SOURCE_DATE_EPOCH": commit_timestamp(workspace_root),
            "CARGO_INCREMENTAL": "0",
            "TZ": "UTC",
            "LC_ALL": "C",
            "ZERO_AR_DATE": "1",
            "CARGO_TARGET_DIR": str(target_directory),
        }
    )
    rustc = subprocess.run(
        ["rustc", "-vV"],
        cwd=workspace_root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    print("Reproducibility environment:")
    print(rustc.stdout.strip())
    print(f"SOURCE_DATE_EPOCH={environment['SOURCE_DATE_EPOCH']}")
    print("CARGO_INCREMENTAL=0 TZ=UTC LC_ALL=C ZERO_AR_DATE=1")
    print(f"Stable Cargo target path: {target_directory}")

    build_temp_root = workspace_root / "build"
    build_temp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="phase7-baseline-", dir=build_temp_root) as temporary:
        baseline_snapshot = Path(temporary)
        baseline_hashes = artifact_hashes(baseline_directory, suffix)
        for name in baseline_hashes:
            shutil.copy2(baseline_directory / name, baseline_snapshot / name)
        run_clean_build(workspace_root, target_directory, environment, cargo)
        clean_release = target_directory / "release"
        hashes = compare_builds(baseline_snapshot, clean_release, suffix)
        for name, digest in hashes.items():
            print(f"byte-identical {name} sha256={digest}")
        for name in hashes:
            shutil.copy2(clean_release / name, output_directory / name)

    print(f"PASS: full clean dependency rebuild matches baseline; verified artifacts copied to {output_directory}")
    return hashes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, default=Path.cwd())
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cargo", default="cargo")
    arguments = parser.parse_args()
    reproducible_release_build(
        arguments.workspace_root,
        arguments.baseline_dir,
        arguments.output_dir,
        arguments.cargo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
