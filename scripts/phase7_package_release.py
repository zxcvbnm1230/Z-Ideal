#!/usr/bin/env python3
"""Create and verify deterministic ZIP release bundles from validated binaries."""

from __future__ import annotations

import argparse
import json
import os
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from phase7_release_manifest import ARTIFACT_STEMS, verify_manifest

SUPPORTED_TARGETS = {
    "linux-x86_64",
    "windows-x86_64",
    "macos-arm64",
    "macos-x86_64",
}
MANIFEST_NAME = "release-manifest.json"
README_NAME = "RELEASE-README.txt"
MANIFEST_TOOL_NAME = "phase7_release_manifest.py"
MANIFEST_TOOL = Path(__file__).with_name(MANIFEST_TOOL_NAME)


def release_readme(target: str) -> str:
    platform = {
        "linux-x86_64": "Linux x86_64",
        "windows-x86_64": "Windows x86_64",
        "macos-arm64": "macOS Apple silicon (arm64)",
        "macos-x86_64": "macOS Intel (x86_64)",
    }[target]
    vulkan_loader = {
        "linux-x86_64": "libvulkan.so.1",
        "windows-x86_64": "vulkan-1.dll",
        "macos-arm64": "libvulkan.dylib (commonly supplied through MoltenVK)",
        "macos-x86_64": "libvulkan.dylib (commonly supplied through MoltenVK)",
    }[target]
    return (
        f"Z Ideal release bundle — {platform}\n"
        "============================================================\n\n"
        "Contents:\n"
        "- z-ideal-editor-app: project editor\n"
        "- z-ideal-runtime-app: standalone game runtime\n"
        "- z-ideal-export: standalone game package exporter\n"
        "- release-manifest.json: SHA-256 and size inventory for the executables\n"
        "- phase7_release_manifest.py: portable inventory verification utility\n\n"
        "System requirements:\n"
        f"- Vulkan loader library: {vulkan_loader}.\n"
        "- A Vulkan 1.3-capable graphics driver compatible with this OS and GPU.\n"
        "- Linux x86_64: glibc 2.39 or newer, libstdc++ with GLIBCXX_3.4.29,\n"
        "  and a Wayland or X11 session with xkbcommon and a working audio backend.\n"
        "- Windows x86_64: Microsoft Visual C++ 2015–2022 Redistributable (x64)\n"
        "  for MSVCP140.dll, VCRUNTIME140.dll, and VCRUNTIME140_1.dll.\n"
        "- macOS arm64 executable baseline: macOS 11.0 or newer.\n"
        "- macOS Intel x86_64 executable baseline: macOS 10.12 or newer.\n"
        "  The installed Vulkan loader/MoltenVK may require a newer macOS version.\n"
        "- All platforms require the OS-supported windowing and audio services.\n\n"
        "The ZIP contains the Z Ideal executables; it does not bundle Vulkan drivers,\n"
        "the Vulkan loader, operating-system libraries, or vendor GPU components.\n"
        "Install/update those using your operating system or GPU vendor.\n\n"
        "Verify the executable inventory after extraction with:\n"
        "  python phase7_release_manifest.py --verify --binary-dir . --manifest release-manifest.json\n\n"
        "The SHA-256 inventory detects accidental changes. It is not a digital\n"
        "signature and does not establish publisher identity. These binaries are\n"
        "not code-signed by this packaging step.\n"
    )


def _zip_info(name: str, mode: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | mode) << 16
    return info


def create_archive(binary_dir: Path, manifest_path: Path, target: str, output: Path) -> None:
    if target not in SUPPORTED_TARGETS:
        raise ValueError(f"unsupported release target: {target}")
    verify_manifest(manifest_path, binary_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["target"] != target:
        raise ValueError(
            f"manifest target {manifest['target']!r} does not match requested target {target!r}"
        )

    suffix = ".exe" if target.startswith("windows-") else ""
    expected_names = sorted(f"{stem}{suffix}" for stem in ARTIFACT_STEMS)
    actual_names = sorted(item["name"] for item in manifest["artifacts"])
    if actual_names != expected_names:
        raise ValueError("release manifest does not contain the exact editor/runtime/exporter set")

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"release archive destination already exists: {output}")

    prefix = f"z-ideal-{target}"
    files = [(name, binary_dir / name, 0o755) for name in expected_names]
    files.extend(
        [
            (MANIFEST_NAME, manifest_path, 0o644),
            (MANIFEST_TOOL_NAME, MANIFEST_TOOL, 0o644),
            (README_NAME, None, 0o644),
        ]
    )

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        with zipfile.ZipFile(temporary_path, "w", allowZip64=True) as archive:
            for name, source, mode in sorted(files, key=lambda item: item[0]):
                payload = (
                    release_readme(target).encode("utf-8")
                    if source is None
                    else source.read_bytes()
                )
                archive.writestr(_zip_info(f"{prefix}/{name}", mode), payload)
        verify_archive(temporary_path, binary_dir, manifest_path, target)
        with temporary_path.open("rb+") as stream:
            os.fsync(stream.fileno())
        # Do not overwrite an archive created concurrently after the initial check.
        os.link(temporary_path, output)
        temporary_path.unlink()
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def verify_archive(archive_path: Path, binary_dir: Path, manifest_path: Path, target: str) -> None:
    metadata = archive_path.lstat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"release archive is not a regular file: {archive_path}")
    verify_manifest(manifest_path, binary_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if target not in SUPPORTED_TARGETS or manifest["target"] != target:
        raise ValueError("archive target does not match the validated release manifest")

    suffix = ".exe" if target.startswith("windows-") else ""
    expected = sorted(
        [f"{stem}{suffix}" for stem in ARTIFACT_STEMS]
        + [MANIFEST_NAME, MANIFEST_TOOL_NAME, README_NAME]
    )
    prefix = f"z-ideal-{target}/"
    with zipfile.ZipFile(archive_path, "r") as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError("release archive contains duplicate paths")
        if sorted(name.removeprefix(prefix) for name in names if name.startswith(prefix)) != expected:
            raise ValueError("release archive has missing or unexpected files")
        if len(names) != len(expected) or any(not name.startswith(prefix) for name in names):
            raise ValueError("release archive contains paths outside its package root")
        for entry in entries:
            path = PurePosixPath(entry.filename)
            mode = entry.external_attr >> 16
            if path.is_absolute() or ".." in path.parts or stat.S_ISLNK(mode):
                raise ValueError(f"release archive contains an unsafe entry: {entry.filename}")
            if entry.is_dir() or not stat.S_ISREG(mode):
                raise ValueError(f"release archive entry is not a regular file: {entry.filename}")
        for name in expected:
            archived = archive.read(f"{prefix}{name}")
            if name == README_NAME:
                if archived != release_readme(target).encode("utf-8"):
                    raise ValueError("release archive README does not match expected requirements")
            else:
                source = (
                    manifest_path
                    if name == MANIFEST_NAME
                    else MANIFEST_TOOL
                    if name == MANIFEST_TOOL_NAME
                    else binary_dir / name
                )
                if archived != source.read_bytes():
                    raise ValueError(f"release archive content differs from source: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()

    if args.verify:
        if args.output is not None or args.archive is None:
            parser.error("--verify requires --archive and cannot be combined with --output")
        verify_archive(args.archive, args.binary_dir, args.manifest, args.target)
        print(f"Verified release archive {args.archive}")
    else:
        if args.output is None or args.archive is not None:
            parser.error("generation requires --output and cannot use --archive")
        create_archive(args.binary_dir, args.manifest, args.target, args.output)
        print(f"Created release archive {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
