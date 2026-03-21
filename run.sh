#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="$HOME/.secret/claude-code-experiments.env"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/.venv"

if [[ ! -f "$ENV_FILE" ]]; then
    echo "Error: $ENV_FILE not found" >&2
    exit 1
fi

# Create virtualenv if missing
if [[ ! -d "$VENV" ]]; then
    echo "Creating virtualenv..."
    python3 -m venv "$VENV"
fi

# Install/sync dependencies if requirements.txt is newer than last install
STAMP="$VENV/.installed"
if [[ ! -f "$STAMP" || "$SCRIPT_DIR/requirements.txt" -nt "$STAMP" ]]; then
    echo "Installing dependencies..."
    "$VENV/bin/pip" install -q -r "$SCRIPT_DIR/requirements.txt"
    echo "Installing aubio (GCC 14 workaround)..."
    CFLAGS="-Wno-incompatible-pointer-types" "$VENV/bin/pip" install -q aubio
    touch "$STAMP"
fi

set -a
source "$ENV_FILE"
set +a

exec "$VENV/bin/python3" "$SCRIPT_DIR/grokker.py" "$@"
