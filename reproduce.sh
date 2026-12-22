#!/usr/bin/env bash
# One-command offline reproduction: verifies the README headline numbers
# against results/*.json, scores a synthetic patient with the locked Cox
# models, and runs the synthetic segmentation check. No secrets, no
# network, no DICOM download. The live demo (demo.py) additionally needs a
# local TCIA NSCLC-Radiomics download and your own GEMINI_API_KEY.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" scripts/reproduce_offline.py
if "$PYTHON" -c "import pytest" 2>/dev/null; then
  "$PYTHON" -m pytest tests/ -q
else
  echo "[SKIP] pytest not installed; install requirements-dev.txt to run the test suite"
fi
