#!/usr/bin/env python3
"""Generate or verify a deterministic SHA-256 inventory for release executables."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Iterable

ARTIFACT_STEMS = (
    "z-ideal-editor-app",
    "z-ideal-runtime-app",
    "z-ideal-export",
)
MANIFEST_FIELDS = {"schema_version", "target", "artifacts"}
ARTIFACT_FIELDS = {"name", "size_bytes", "sha256"}


def hash_regular_file(path: Path) -> dict[str, object]:
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"artifact is not a regular file: {path}")

    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ValueError(f"artifact changed while opening: {path}")
        while chunk := stream.read(1024 * 1024):
            byte_count += len(chunk)
            digest.update(chunk)
        after = os.fstat(stream.fileno())

    # Compare descriptor metadata with itself across the read. On Windows,
    # lstat(path) and fstat(handle) can report different timestamp precision;
    # use the path stat only to detect replacement of the opened file.
    path_after = path.lstat()
    if (
        (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        != (
            opened.st_dev,
            opened.st_ino,
            opened.st_size,
            opened.st_mtime_ns,
            opened.st_ctime_ns,
        )
        or (path_after.st_dev, path_after.st_ino) != (opened.st_dev, opened.st_ino)
        or not stat.S_ISREG(path_after.st_mode)
        or byte_count != opened.st_size
    ):
        raise ValueError(f"artifact changed while hashing: {path}")

    return {
        "name": path.name,
        "size_bytes": byte_count,
        "sha256": digest.hexdigest(),
    }


def build_manifest(target: str, paths: Iterable[Path]) -> dict[str, object]:
    if not target or target.strip() != target or any(c in target for c in "\r\n"):
        raise ValueError("target must be a non-empty, single-line identifier")

    artifacts = sorted(
        (hash_regular_file(path) for path in paths),
        key=lambda item: str(item["name"]),
    )
    names = [str(item["name"]) for item in artifacts]
    if not artifacts:
        raise ValueError("at least one release artifact is required")
    if len(names) != len(set(names)):
        raise ValueError("release artifact filenames must be unique")

    return {"schema_version": 1, "target": target, "artifacts": artifacts}


def verify_manifest(manifest_path: Path, binary_dir: Path) -> None:
    metadata = manifest_path.lstat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"release manifest is not a regular file: {manifest_path}")
    if metadata.st_size > 1024 * 1024:
        raise ValueError("release manifest exceeds the 1 MiB size limit")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read release manifest {manifest_path}: {error}") from error

    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_FIELDS:
        raise ValueError("release manifest has missing or unknown fields")
    version = manifest["schema_version"]
    if not isinstance(version, int) or isinstance(version, bool) or version != 1:
        raise ValueError(f"unsupported release manifest schema: {version}")
    target = manifest["target"]
    if (
        not isinstance(target, str)
        or not target
        or target.strip() != target
        or any(character in target for character in "\r\n")
    ):
        raise ValueError("release manifest target is invalid")
    artifacts = manifest["artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("release manifest inventory must be a non-empty array")

    names: list[str] = []
    for item in artifacts:
        if not isinstance(item, dict) or set(item) != ARTIFACT_FIELDS:
            raise ValueError("release manifest artifact has missing or unknown fields")
        name = item["name"]
        size = item["size_bytes"]
        digest = item["sha256"]
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or Path(name).name != name
            or "/" in name
            or "\\" in name
        ):
            raise ValueError(f"release manifest contains an unsafe artifact name: {name!r}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f"release manifest size is invalid for {name}")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"release manifest SHA-256 is invalid for {name}")
        names.append(name)

    if names != sorted(names) or len(names) != len(set(names)):
        raise ValueError("release manifest artifacts must be uniquely sorted by filename")

    for item in artifacts:
        actual = hash_regular_file(binary_dir / item["name"])
        if actual["size_bytes"] != item["size_bytes"] or actual["sha256"] != item["sha256"]:
            raise ValueError(f"release artifact does not match manifest: {item['name']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, required=True)
    parser.add_argument("--target", help="stable target label for generation")
    parser.add_argument("--output", type=Path, help="manifest path for generation")
    parser.add_argument("--verify", action="store_true", help="verify artifacts against --manifest")
    parser.add_argument("--manifest", type=Path, help="existing manifest path for verification")
    args = parser.parse_args()

    if args.verify:
        if args.target is not None or args.output is not None or args.manifest is None:
            parser.error("--verify requires --manifest and cannot be combined with --target or --output")
        verify_manifest(args.manifest, args.binary_dir)
        print(f"Verified release artifacts listed in {args.manifest}")
        return 0

    if args.target is None or args.output is None or args.manifest is not None:
        parser.error("generation requires --target and --output and cannot use --manifest")

    suffix = ".exe" if os.name == "nt" else ""
    paths = [args.binary_dir / f"{stem}{suffix}" for stem in ARTIFACT_STEMS]
    manifest = build_manifest(args.target, paths)
    encoded = json.dumps(manifest, indent=2, sort_keys=True) + "\n"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    created_temporary = False
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            created_temporary = True
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, args.output)
    except Exception:
        if created_temporary:
            temporary.unlink(missing_ok=True)
        raise
    print(f"Wrote SHA-256 inventory for {len(paths)} release artifacts to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
