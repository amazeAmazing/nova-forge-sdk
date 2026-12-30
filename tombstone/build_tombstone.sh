#!/usr/bin/env bash
# Build and verify the amzn-nova-forge 2.0.0 tombstone wheel + sdist.
# Usage: ./build_tombstone.sh   (from this directory). Output: ./dist/
# This script does NOT upload anything. Upload is a separate, reviewed step
# (twine upload dist/*).
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

rm -rf dist build ./*.egg-info
"$PY" -m venv "$WORK/build-venv"
"$WORK/build-venv/bin/pip" install -q build twine
"$WORK/build-venv/bin/python" -m build --outdir dist .
"$WORK/build-venv/bin/twine" check --strict dist/*

echo "== Wheel contents =="
"$WORK/build-venv/bin/python" -m zipfile -l dist/*.whl

# The wheel must hold only the stub package and metadata.
unexpected=$("$WORK/build-venv/bin/python" -m zipfile -l dist/*.whl | awk 'NR>1{print $1}' \
  | grep -v -E '^(amzn_nova_forge/__init__\.py|amzn_nova_forge-2\.0\.0\.dist-info/.*)$' || true)
if [[ -n "$unexpected" ]]; then
  echo "FAIL: unexpected files in wheel:"; echo "$unexpected"; exit 1
fi

echo "== Install test =="
"$PY" -m venv "$WORK/test-venv"
"$WORK/test-venv/bin/pip" install -q --no-index dist/*.whl
"$WORK/test-venv/bin/pip" show amzn-nova-forge | grep -E '^(Name|Version|Requires):'
if out=$("$WORK/test-venv/bin/python" -c "import amzn_nova_forge" 2>&1); then
  echo "FAIL: import succeeded"; exit 1
fi
echo "$out" | tail -1
echo "$out" | grep -q "ImportError: amzn-nova-forge has been discontinued" \
  || { echo "FAIL: unexpected import error"; exit 1; }
if "$WORK/test-venv/bin/python" -c "import amzn_nova_forge.model" 2>/dev/null; then
  echo "FAIL: submodule import succeeded"; exit 1
fi

echo "== sha256 =="
shasum -a 256 dist/* 2>/dev/null || sha256sum dist/*
echo "OK: tombstone built and verified in ./dist (not uploaded)"
