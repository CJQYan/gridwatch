#!/usr/bin/env bash
# GridWatch: set up on first run, then start the app on this computer (http://127.0.0.1:7860).
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "Setting up GridWatch (first run only, a few minutes)..."
  PY=""
  for v in 3.12 3.13 3.11 3.10; do
    if command -v "python$v" >/dev/null 2>&1; then PY="python$v"; break; fi
  done
  PY="${PY:-python3}"
  if ! "$PY" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)'; then
    echo "GridWatch needs Python 3.10 to 3.13 (found $("$PY" --version 2>&1)). Install Python 3.12 and run this again."
    exit 1
  fi
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi
[ -f .env ] || echo "Note: no .env file. Copy .env.example to .env and add your keys. The Dashboard works without them."
exec .venv/bin/python app.py
