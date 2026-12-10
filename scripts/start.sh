#!/usr/bin/env bash
# offGrid Startup Script
# Launches local OpenSet-LLM (if not already running) and the Flask web interface.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

OPENSET_BIN="$(command -v openset-llm || echo "$HOME/.local/bin/openset-llm")"
MODEL_TIER="${OPENSET_MODEL_TIER:-2b}"
LLM_PID=""

cleanup() {
  if [ -n "$LLM_PID" ] && kill -0 "$LLM_PID" 2>/dev/null; then
    echo ""
    echo "==> Stopping local OpenSet-LLM server (PID $LLM_PID)..."
    kill "$LLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if curl -sf http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
  echo "==> OpenSet-LLM already running on http://127.0.0.1:8080"
else
  if [ ! -x "$OPENSET_BIN" ]; then
    echo "Error: openset-llm not found at $OPENSET_BIN." >&2
    echo "Install it via: curl -fsSL https://raw.githubusercontent.com/opensetlabs/openset-llm/main/get.sh | OPENSET_LLM_MODEL=2b bash" >&2
    exit 1
  fi
  echo "==> Starting OpenSet-LLM (--model $MODEL_TIER --no-webui)..."
  "$OPENSET_BIN" serve --model "$MODEL_TIER" --no-webui >/tmp/offgrid-llm.log 2>&1 &
  LLM_PID=$!

  echo "==> Waiting for OpenSet-LLM on 127.0.0.1:8080..."
  for _ in $(seq 1 45); do
    if curl -sf http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

echo "==> Starting offGrid Flask server on http://${FLASK_HOST:-127.0.0.1}:${FLASK_PORT:-5000}..."
exec ./venv/bin/python app.py
