#!/usr/bin/env bash
set -euo pipefail
export PATH="$PWD/.venv/bin:$PATH"
ruff check src tests scripts
pytest -q
echo OK
