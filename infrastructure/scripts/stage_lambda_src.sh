#!/usr/bin/env bash
# Stage a minimal Lambda source tree into infrastructure/.lambda_src/ so that `sam build`
# never packages .venv/, node_modules/, .git/, raw media, or local state files.
# The staged tree mirrors the repository layout so REPO_ROOT resolution stays correct.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${REPO_ROOT}/infrastructure/.lambda_src"

rm -rf "${OUT}"
mkdir -p "${OUT}"

copy() { mkdir -p "${OUT}/$(dirname "$1")"; cp -R "${REPO_ROOT}/$1" "${OUT}/$1"; }

copy backend/__init__.py 2>/dev/null || true
copy backend/schemas
copy backend/inference_lambda
copy backend/api_lambda
copy ml/__init__.py 2>/dev/null || true
copy ml/audio/ontology.py
copy ml/audio/yamnet_class_map.csv
copy ml/datasets/pilot_generator.py
copy ml/datasets/replay_sessions_pilot_v1.json
copy ml/fusion/features.py
copy ml/fusion/trainer.py
copy ml/manifests/dataset_manifest_v1.json
copy ml/artifacts/v1.0.0
copy edge-agent/config/station_zones.json
copy docs/contracts

# Exclude the local-only HTTP adapter and Python caches from the cloud package.
rm -f "${OUT}/backend/api_lambda/local_server.py"
find "${OUT}" -name "__pycache__" -type d -prune -exec rm -rf {} +

cp "${REPO_ROOT}/infrastructure/lambda_requirements.txt" "${OUT}/requirements.txt"

echo "Staged Lambda source at ${OUT} ($(du -sh "${OUT}" | cut -f1))"
