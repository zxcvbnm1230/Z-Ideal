#!/usr/bin/env python3
"""Export, relocate, and headlessly validate a package on the current CI host."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path


def current_target() -> tuple[str, str]:
    operating_system = {
        "Linux": "linux",
        "Windows": "windows",
        "Darwin": "macos",
    }.get(platform.system())
    architecture = {
        "x86_64": "x86_64",
        "AMD64": "x86_64",
        "aarch64": "aarch64",
        "arm64": "aarch64",
        "ARM64": "aarch64",
    }.get(platform.machine())
    if operating_system is None or architecture is None:
        raise RuntimeError(
            f"unsupported CI host: {platform.system()}/{platform.machine()}"
        )
    return operating_system, architecture


def run_checked(command: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {command!r}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, required=True)
    args = parser.parse_args()

    target_os, target_arch = current_target()
    suffix = ".exe" if target_os == "windows" else ""
    exporter = (args.binary_dir / f"z-ideal-export{suffix}").resolve(strict=True)
    runtime = (args.binary_dir / f"z-ideal-runtime-app{suffix}").resolve(strict=True)
    fixture = (
        Path(__file__).resolve().parent.parent
        / "crates/z-ideal-runtime/tests/fixtures/sample_scene.gltf"
    )
    if not fixture.is_file():
        raise FileNotFoundError(f"tracked clean-room glTF fixture is missing: {fixture}")

    with tempfile.TemporaryDirectory(prefix="z-ideal-cross-platform-package-") as temporary:
        root = Path(temporary)
        project = root / "source-project"
        (project / "scenes/models").mkdir(parents=True)
        shutil.copy2(fixture, project / "scenes/models/sample_scene.gltf")
        scene = {
            "schema_version": 1,
            "next_scene_entity_id": 3,
            "entities": [
                {
                    "id": 1,
                    "parent": None,
                    "components": {
                        "z_ideal.transform": {
                            "schema_version": 1,
                            "data": {
                                "translation": [0.0, 0.0, 5.0],
                                "rotation": [0.0, 0.0, 0.0, 1.0],
                                "scale": [1.0, 1.0, 1.0],
                            },
                        },
                        "z_ideal.camera.perspective": {
                            "schema_version": 1,
                            "data": {
                                "vertical_fov_radians": 1.0471976,
                                "aspect_ratio": 1.7777778,
                                "near_plane": 0.1,
                                "far_plane": 1000.0,
                            },
                        },
                    },
                },
                {
                    "id": 2,
                    "parent": None,
                    "components": {
                        "z_ideal.transform": {
                            "schema_version": 1,
                            "data": {
                                "translation": [0.0, 0.0, 0.0],
                                "rotation": [0.0, 0.0, 0.0, 1.0],
                                "scale": [1.0, 1.0, 1.0],
                            },
                        },
                        "z_ideal.gltf.mesh_instance": {
                            "schema_version": 1,
                            "data": {
                                "source_uri": "models/sample_scene.gltf",
                                "mesh_index": 0,
                                "source_node_index": 0,
                            },
                        },
                    },
                },
            ],
        }
        scene_path = project / "scenes/main.zscene"
        scene_path.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")

        exported = root / "exports/game"
        export_result = run_checked(
            [
                str(exporter),
                "--name",
                "Z Ideal Cross-Platform Package Smoke",
                "--project",
                str(project),
                "--scene",
                "scenes/main.zscene",
                "--runtime",
                str(runtime),
                "--target-os",
                target_os,
                "--target-arch",
                target_arch,
                "--output",
                str(exported),
            ]
        )
        if "exported" not in (export_result.stdout + export_result.stderr).lower():
            raise RuntimeError("exporter did not report successful package creation")

        relocated = root / "relocated/game"
        relocated.parent.mkdir(parents=True)
        shutil.move(str(exported), str(relocated))
        hidden_source = root / "source-project-unavailable"
        shutil.move(str(project), str(hidden_source))
        if project.exists():
            raise RuntimeError("source project unexpectedly remains at its original path")

        packaged_runtime = relocated / "bin" / runtime.name
        validation = run_checked(
            [str(packaged_runtime), "--validate-package", "."],
            cwd=relocated,
        )
        combined = validation.stdout + validation.stderr
        if "game package validation succeeded without starting graphics" not in combined:
            raise RuntimeError(
                "runtime did not report successful headless validation\n"
                f"stdout:\n{validation.stdout}\nstderr:\n{validation.stderr}"
            )

        mismatch = root / "target-mismatch"
        shutil.copytree(relocated, mismatch)
        manifest_path = mismatch / "game-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["target_os"] = "windows" if target_os != "windows" else "linux"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        rejected = subprocess.run(
            [str(mismatch / "bin" / runtime.name), "--validate-package", "."],
            cwd=mismatch,
            text=True,
            capture_output=True,
            check=False,
        )
        rejection = rejected.stdout + rejected.stderr
        if rejected.returncode == 0 or "game package targets" not in rejection:
            raise RuntimeError(
                "runtime failed to reject a package with a mismatched target\n"
                f"stdout:\n{rejected.stdout}\nstderr:\n{rejected.stderr}"
            )

    print(
        f"PASS: {target_os}/{target_arch} exporter produced a relocatable package; "
        "the packaged runtime verified it without graphics, and rejected a target mismatch."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
