#!/usr/bin/env bash
# offGrid Setup Script (Ubuntu / WSL2 Linux)
# Installs Python dependencies and downloads local STT/TTS models for 100% offline runtime.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "==> Checking Python 3..."
command -v python3 >/dev/null 2>&1 || { echo "Error: python3 is required." >&2; exit 1; }

if ! command -v tesseract >/dev/null 2>&1; then
  echo "Warning: tesseract-ocr binary not found. Install it for scanned PDF OCR via:" >&2
  echo "  sudo apt-get update && sudo apt-get install -y tesseract-ocr" >&2
fi

if [ ! -d "venv" ]; then
  echo "==> Creating virtual environment in ./venv..."
  python3 -m venv venv
fi

echo "==> Installing CPU-only PyTorch and Python dependencies from requirements.txt..."
./venv/bin/pip install --upgrade pip
./venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
./venv/bin/pip install -r requirements.txt

echo "==> Downloading local voice & embedding models for 100% offline runtime..."
./venv/bin/python - <<'PYEOF'
from pathlib import Path
from huggingface_hub import snapshot_download
import piper.download_voices as dv

stt_dir = Path("models/stt/tiny.en")
tts_dir = Path("models/tts")
emb_dir = Path("models/embeddings/bge-small-en-v1.5")
stt_dir.mkdir(parents=True, exist_ok=True)
tts_dir.mkdir(parents=True, exist_ok=True)
emb_dir.mkdir(parents=True, exist_ok=True)

if not (stt_dir / "model.bin").is_file():
    print("Downloading faster-whisper tiny.en...")
    snapshot_download(repo_id="Systran/faster-whisper-tiny.en", local_dir=str(stt_dir))
else:
    print("STT model already present:", stt_dir)

if not (tts_dir / "en_US-lessac-medium.onnx").is_file():
    print("Downloading piper en_US-lessac-medium...")
    dv.download_voice("en_US-lessac-medium", tts_dir)
else:
    print("TTS voice already present:", tts_dir)

if not (emb_dir / "config.json").is_file():
    print("Downloading BAAI/bge-small-en-v1.5 embedding model...")
    snapshot_download(repo_id="BAAI/bge-small-en-v1.5", local_dir=str(emb_dir))
else:
    print("Embedding model already present:", emb_dir)
PYEOF

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "==> Created .env from .env.example"
fi

echo "==> Checking OpenSet-LLM installation..."
if command -v openset-llm >/dev/null 2>&1 || [ -x "$HOME/.local/bin/openset-llm" ]; then
  echo "OpenSet-LLM is installed."
else
  echo "OpenSet-LLM not found. Install it with:"
  echo "  curl -fsSL https://raw.githubusercontent.com/opensetlabs/openset-llm/main/get.sh | OPENSET_LLM_MODEL=2b bash"
fi

echo "==> Setup complete. Run ./scripts/start.sh to start offGrid."
