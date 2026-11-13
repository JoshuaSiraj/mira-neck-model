#!/usr/bin/env bash
# Build an Apptainer/SIF image with pixitainer.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="${1:-mira-neck.sif}"

pixi containerize -s -o "$OUT" \
  --add-file pyproject.toml:/opt/conf/pyproject.toml \
  --add-file mira_neck:/opt/conf/mira_neck \
  --add-file LICENSE:/opt/conf/LICENSE \
  --add-file README.md:/opt/conf/README.md

echo "Built $OUT"
