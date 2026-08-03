#!/usr/bin/env bash
# Build all images needed for E2E under vpa-pipeline/
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== 1/4 Stella (GPU) — from ./vslam ==="
if docker image inspect stella_vslam-iridescence:latest >/dev/null 2>&1; then
  echo "Image stella_vslam-iridescence:latest already present (skip). Rebuild with: docker compose --profile build build stella"
else
  docker compose --profile build build stella
fi

echo "=== 2/4 Stella tools (open3d export/align) ==="
docker compose --profile build build stella-tools

echo "=== 3/4 Matching (GPU) ==="
docker compose build matching

echo "=== 4/4 Site-report / chat (CPU + SAM2 baked in) ==="
if [[ ! -d docker/wheels ]] || [[ "$(ls docker/wheels/*.whl 2>/dev/null | wc -l)" -lt 10 ]]; then
  echo "Fetching offline wheels (base deps)..."
  ./scripts/fetch_wheels.sh
fi
# SAM2/torch always installed by Dockerfile.site-report; USE_SAM2 in .env is runtime only
docker build --network=host -f docker/Dockerfile.site-report -t vpa-pipeline-site-report:latest .

echo ""
echo "Done. Images:"
docker images --format 'table {{.Repository}}\t{{.Tag}}\t{{.Size}}' | grep -E 'REPOSITORY|stella_vslam|vpa-pipeline-stella-tools|vpa-pipeline' || true
echo ""
echo "From scratch:"
echo "  ./scripts/seed_incoming.sh maaksons-001"
echo "  ./scripts/run_e2e.sh maaksons-001"
echo "  ./scripts/chat.sh maaksons-001"
