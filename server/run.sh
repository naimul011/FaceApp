#!/usr/bin/env bash
# ./run.sh          this computer only
# ./run.sh --lan    let the phone connect
cd "$(dirname "$0")"
exec .venv/bin/python -m faceapp "$@"
