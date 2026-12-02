#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 <z-ideal-export> <z-ideal-runtime-app>" >&2
    exit 2
fi

EXPORTER=$(realpath "$1")
RUNTIME=$(realpath "$2")
ROOT=$(mktemp -d "${TMPDIR:-/tmp}/z-ideal-clean-room.XXXXXX")
cleanup() { rm -rf "$ROOT"; }
trap cleanup EXIT

PROJECT="$ROOT/source-project"
mkdir -p "$PROJECT/scenes/models" "$ROOT/releases" "$ROOT/relocated"
cp "$(dirname "$0")/../crates/z-ideal-runtime/tests/fixtures/sample_scene.gltf" \
    "$PROJECT/scenes/models/sample_scene.gltf"
cat > "$PROJECT/scenes/main.zscene" <<'SCENE'
{
  "schema_version": 1,
  "next_scene_entity_id": 3,
  "entities": [
    {
      "id": 1,
      "parent": null,
      "components": {
        "z_ideal.transform": {
          "schema_version": 1,
          "data": { "translation": [0.0, 0.0, 5.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] }
        },
        "z_ideal.camera.perspective": {
          "schema_version": 1,
          "data": { "vertical_fov_radians": 1.0471976, "aspect_ratio": 1.7777778, "near_plane": 0.1, "far_plane": 1000.0 }
        }
      }
    },
    {
      "id": 2,
      "parent": null,
      "components": {
        "z_ideal.transform": {
          "schema_version": 1,
          "data": { "translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] }
        },
        "z_ideal.gltf.mesh_instance": {
          "schema_version": 1,
          "data": { "source_uri": "models/sample_scene.gltf", "mesh_index": 0, "source_node_index": 0 }
        }
      }
    }
  ]
}
SCENE

"$EXPORTER" \
    --name "Z Ideal Clean Room Smoke Test" \
    --project "$PROJECT" \
    --scene scenes/main.zscene \
    --runtime "$RUNTIME" \
    --target-os "$(uname -s | tr '[:upper:]' '[:lower:]' | sed 's/darwin/macos/')" \
    --target-arch "$(uname -m | sed 's/amd64/x86_64/; s/arm64/aarch64/')" \
    --output "$ROOT/releases/game"

mv "$ROOT/releases/game" "$ROOT/relocated/game"
mv "$PROJECT" "$ROOT/source-project-unavailable"

PACKAGE="$ROOT/relocated/game"
cd "$PACKAGE"
set +e
timeout --signal=TERM --kill-after=3s 20s \
    "./bin/$(basename "$RUNTIME")" --package . --profile-frames > "$ROOT/runtime.log" 2>&1
STATUS=$?
set -e

cat "$ROOT/runtime.log"
if [[ -e "$PROJECT" ]]; then
    echo "source project unexpectedly remains available" >&2
    exit 1
fi
if [[ "$STATUS" -ne 124 && "$STATUS" -ne 143 ]]; then
    echo "runtime exited before the smoke-test timeout (status $STATUS)" >&2
    exit 1
fi
if ! grep -q "verified game package before runtime startup" "$ROOT/runtime.log"; then
    echo "runtime did not verify the relocated game package" >&2
    exit 1
fi
if ! grep -q "first packaged-runtime PBR scene frame recorded" "$ROOT/runtime.log"; then
    echo "runtime did not render the packaged glTF scene" >&2
    exit 1
fi
if ! grep -q "first Vulkan frame submitted and presented" "$ROOT/runtime.log"; then
    echo "runtime did not present a Vulkan frame from the relocated package" >&2
    exit 1
fi
if ! python3 - "$ROOT/runtime.log" <<'PYPROFILE'
import pathlib
import re
import sys

log = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
log = re.sub(r"\x1b\[[0-9;]*m", "", log)
if not re.search(r"gpu_timestamp_samples\s*=\s*[1-9][0-9]*", log):
    raise SystemExit("runtime did not report GPU timestamp samples while profiling the Vulkan frame")
PYPROFILE
then
    exit 1
fi

echo "PASS: relocated runtime verified the package, rendered and presented its glTF scene, and reported GPU timestamp samples without the source project."

# The target metadata is checked before native window or Vulkan initialization.
MISMATCH_PACKAGE="$ROOT/target-mismatch"
cp -a "$PACKAGE" "$MISMATCH_PACKAGE"
python3 - "$MISMATCH_PACKAGE/game-manifest.json" <<'PYMANIFEST'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
manifest = json.loads(path.read_text(encoding="utf-8"))
manifest["target_os"] = "windows" if manifest["target_os"] != "windows" else "linux"
path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PYMANIFEST
set +e
timeout --signal=TERM --kill-after=3s 5s \
    "$MISMATCH_PACKAGE/bin/$(basename "$RUNTIME")" --package "$MISMATCH_PACKAGE" > "$ROOT/target-mismatch.log" 2>&1
MISMATCH_STATUS=$?
set -e
cat "$ROOT/target-mismatch.log"
if [[ "$MISMATCH_STATUS" -eq 0 || "$MISMATCH_STATUS" -eq 124 || "$MISMATCH_STATUS" -eq 143 ]]; then
    echo "runtime did not reject a mismatched package target" >&2
    exit 1
fi
if ! grep -q "game package targets" "$ROOT/target-mismatch.log"; then
    echo "runtime mismatch failure did not explain the package target" >&2
    exit 1
fi
if grep -q "runtime window created" "$ROOT/target-mismatch.log"; then
    echo "runtime created a window before rejecting the package target" >&2
    exit 1
fi

echo "PASS: runtime rejected a mismatched package target before window creation."
