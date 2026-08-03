#!/usr/bin/env bash
# Download cp311 wheels on the host (where DNS works) for offline Docker installs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHEEL_DIR="$ROOT/docker/wheels"
mkdir -p "$WHEEL_DIR"
cd "$ROOT"

REQ="$(mktemp)"
python3 - <<'PY' >"$REQ"
import tomllib
from pathlib import Path
for name in ["packages/common/pyproject.toml", "packages/vpa_ai/pyproject.toml"]:
    data = tomllib.loads(Path(name).read_text())
    for dep in data.get("project", {}).get("dependencies", []):
        print(dep)
print("opencv-python-headless")
PY

pip download -d "$WHEEL_DIR" \
  --python-version 311 --only-binary=:all: \
  -r "$REQ" setuptools wheel packaging
rm -f "$REQ"
echo "Wheels ready: $(ls "$WHEEL_DIR" | wc -l) files in $WHEEL_DIR"
echo "Next: docker build --network=host -f docker/Dockerfile.site-report -t vpa-pipeline-site-report:latest ."
