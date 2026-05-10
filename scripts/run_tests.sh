#!/usr/bin/env bash
# Run the full test suite.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate 2>/dev/null || true
pytest -v "$@"
