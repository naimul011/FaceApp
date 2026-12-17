#!/usr/bin/env bash
# Create the server's own small virtualenv. Models and GPU libraries stay in the
# FaceFusion and diffusers environments named in .env (see .env.example).
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
  uv venv --quiet --allow-existing .venv
  uv pip install --quiet --python .venv/bin/python -r requirements.txt
else
  python3 -m venv .venv   # Debian/Ubuntu: sudo apt install python3-venv
  .venv/bin/pip install --quiet -r requirements.txt
fi
echo "Ready. Start it with: ./run.sh --lan"
