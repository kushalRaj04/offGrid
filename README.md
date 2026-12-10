# offGrid

> **Your AI. Your Machine. Your Rules.**

**offGrid** is a privacy-focused, locally running AI assistant powered by **OpenSet-LLM**. It enables users to interact with an AI model locally without depending on external AI APIs, cloud servers, CDNs, or online fonts.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## 1. What Is offGrid?

offGrid is a self-hosted, ChatGPT-style web assistant built with **Python Flask**, **SQLite**, **OpenSet-LLM**, **faster-whisper**, **Piper TTS**, and **pypdf**. Every layer—from LLM inference and document indexing to speech recognition and text-to-speech—executes strictly on your local machine (`127.0.0.1`).

---

## 2. How offGrid Differs From ChatGPT

| Dimension | ChatGPT (Cloud) | offGrid (Local) |
| --- | --- | --- |
| **Inference Location** | Remote cloud GPUs | Local CPU via OpenSet-LLM (`127.0.0.1:8080`) |
| **Internet Requirement** | Required | **Zero internet needed at runtime** |
| **Data & PDF Privacy** | Prompts & files leave your device | Chats, PDFs & audio stay in local SQLite (`data/assistant.db`) |
| **API Keys & Subscriptions** | Account + per-token / monthly cost | Free, no API keys, loopback-only enforcement |
| **Frontend Assets** | Remote bundles / web fonts | 100% self-hosted HTML/CSS/JS, system fonts, inline SVGs |

---

## 3. Architecture & Technologies

```text
Browser UI (http://127.0.0.1:5000) — Self-hosted HTML/CSS/JS + Pure SVG Charts
   │
   ├──► Flask Backend (app.py)
   │       ├── services/storage.py    ──► SQLite WAL (data/assistant.db)
   │       ├── services/pdf_qa.py     ──► pypdf + overlapping chunker + BM25 ranker
   │       ├── services/voice.py      ──► PyAV decoder + faster-whisper STT + Piper TTS
   │       └── services/telemetry.py  ──► psutil host CPU/RAM & llama-server RSS monitor
   │
   └──► Local OpenSet-LLM Server (http://127.0.0.1:8080/v1/chat/completions)
           └── PrismML ternary GGUF weights (e.g., 2B 1.75 bpw) via llama-server
```

- **Backend**: Python 3.12, Flask 3.1.3, `flask-cors`, `requests`, `sqlite3` (WAL mode)
- **LLM Engine**: OpenSet-LLM (`llama-server` OpenAI-compatible API, enforced loopback-only)
- **Document QA**: `pypdf` + offline BM25 (`k1=1.5`, `b=0.75`) + phrase boost
- **Voice Input / Output**: `faster-whisper` (`tiny.en` INT8, `local_files_only=True`) + `av` (PyAV) + `piper-tts` (`en_US-lessac-medium` ONNX)
- **Telemetry**: `psutil` + pure-SVG charts

---

## 4. Features

### Currently Implemented
- **Modern Responsive ChatGPT-Style UI**: Collapsible sidebar, mobile drawer, dark mode and light mode, Markdown tables, syntax-styled code blocks with one-click Copy, and welcome prompt starters.
- **Persistent Conversation Management**: Local SQLite storage (`data/assistant.db`) with instant search, pinning, renaming, clearing, deletion, Markdown/JSON export, and automatic one-time migration from legacy browser `localStorage` chats.
- **Real-Time SSE Token Streaming**: Token-by-token streaming via `POST /api/chat/stream` with live cursor, `AbortController` **Stop** support, and backwards-compatible `POST /api/chat`.
- **Offline PDF Upload & Grounded Document Q&A**: Drag-and-drop or attach `.pdf` files; pages are extracted and indexed locally, with clickable `[Source N]` citations showing filename, page number, relevance score, and excerpt.
- **Local Voice Input (STT) & Output (TTS)**: Browser microphone recording transcribed locally with `faster-whisper`, plus per-message **Speak / Stop**, speech speed control, and **Auto-Speak** using `piper-tts`.
- **Performance Dashboard**: Real-time host CPU%, RAM usage, Flask & `llama-server` RSS, average/peak `tok/s`, TTFT, pure-SVG throughput chart, and recent run history (`GET /api/metrics`).

### Planned Features (Not Yet Implemented)
- OCR fallback (e.g., Tesseract) for scanned image-only PDFs without embedded text.
- Hybrid dense vector embeddings alongside BM25 for semantic synonym search.
- Sliding-window conversation summarization for ultra-long multi-turn chats beyond 4K context.
- Sentence-by-sentence streaming TTS synthesis during token generation.

---

## 5. System & Hardware Requirements

Verified against OpenSet-LLM documentation and local model footprints:

| Component | Minimum (`2b` model) | Recommended (`4b` / `9b` + Voice) |
| --- | --- | --- |
| **OS** | Linux x86-64 or Windows WSL2 (Ubuntu 22.04+ / Debian 12+, glibc 2.35+) | Ubuntu 24.04 on WSL2 or native Linux |
| **CPU** | x86-64 with AVX2 | x86-64 with AVX-512 VNNI + VBMI (or AVX2) |
| **RAM** | 2 GB free (OpenSet-LLM `2b` floor) | 4–8 GB free (comfortable for LLM + Whisper + Piper) |
| **Disk Space** | ~1.5 GB (`2b` model + venv + STT/TTS models) | 5–10 GB if installing `4b` or `9b` models |
| **Python** | Python 3.10+ | Python 3.12 |

---

## 6. Installation

### Step 1: Install OpenSet-LLM & Download a Model (Ubuntu / WSL2)

Install OpenSet-LLM with the lightweight `2b` model (~0.4 GB download):

```bash
curl -fsSL https://raw.githubusercontent.com/opensetlabs/openset-llm/main/get.sh | OPENSET_LLM_MODEL=2b bash
```

To check your CPU path and RAM compatibility, or install additional model tiers (`4b`, `9b`, `27b`):

```bash
openset-llm check
openset-llm install --model 4b   # optional larger model
```

### Step 2: Set Up offGrid

Clone the repository and run the setup script (creates `./venv`, installs Python packages, downloads local `faster-whisper tiny.en` + `piper en_US-lessac-medium` models, and creates `.env` from `.env.example`):

```bash
git clone https://github.com/kushalRaj04/offGrid.git
cd offGrid
chmod +x scripts/setup.sh scripts/start.sh
./scripts/setup.sh
```

Or manually:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

---

## 7. Running offGrid

### Option A: One-Command Startup

```bash
./scripts/start.sh
```

### Option B: Manual Two-Terminal Startup

**Terminal 1 — Start the local OpenSet-LLM server (pass physical core count via `--threads` for fastest CPU speed):**

```bash
openset-llm serve --model 2b --threads "$(nproc --all | awk '{print int($1/2) > 0 ? int($1/2) : 1}')" --no-webui
```

*(Or explicitly e.g. `openset-llm serve --model 2b --threads 8 --no-webui` on an 8-core / 16-thread CPU.)*

Verify the model server is responding on `127.0.0.1:8080`:

```bash
curl http://127.0.0.1:8080/v1/models
```

**Terminal 2 — Start the Flask backend:**

```bash
source venv/bin/activate
python app.py
```

**Open the frontend:**
Visit **`http://127.0.0.1:5000`** in your browser.

---

## 8. Using PDF Q&A and Voice Features

### PDF Document Question Answering
1. Click the **paperclip** button in the composer (or drag and drop any `.pdf` file onto the chat window).
2. offGrid extracts text per page, chunks it locally, and displays an attachment pill showing page and chunk counts.
3. Ask questions about the PDF; keep **Use PDF context** checked to inject top-ranked excerpts and display clickable `[Source N]` page citations beneath the reply.

### Voice Input (STT) & Voice Output (TTS)
- **Voice Input**: Click the **Microphone** button to record audio in the browser, then click it again to transcribe locally with `faster-whisper` (`tiny.en`). Enable **Auto-send after voice STT** in Settings for hands-free prompts.
- **Voice Output**: Click **Speak** beneath any assistant response to synthesize speech locally with `piper-tts`, or toggle the **Speaker** button in the composer to auto-speak every new reply. Adjust speech speed (`0.7x`–`1.5x`) in Settings.

---

## 9. Verifying Offline Operation & Running Tests

Run the automated integration test suite (requires OpenSet-LLM running on `127.0.0.1:8080`):

```bash
./venv/bin/python tests/test_offline_assistant.py
```

To verify 100% offline behavior:
1. Disconnect Wi-Fi / Ethernet on your machine.
2. Open browser DevTools (`F12`) $\rightarrow$ **Network** tab and reload `http://127.0.0.1:5000`.
3. Confirm every request targets `127.0.0.1:5000` only, with zero external URLs or CDN requests.

---

## 10. Screenshots

### Dark Mode Chat & Local Metrics
![offGrid Dark Mode Chat](docs/screenshots/01-chat-dark.png)

### Live SSE Streaming (Dark Mode)
![offGrid Live Streaming in Dark Mode](docs/screenshots/02-streaming-dark.jpg)

### Light Mode & Structured Markdown Streaming
![offGrid Light Mode Streaming](docs/screenshots/03-chat-light-streaming.jpg)

### Local Voice Output (Piper TTS Active)
![offGrid Local Piper TTS Playback](docs/screenshots/04-voice-tts-light.jpg)

See [docs/screenshots/README.md](docs/screenshots/README.md) for screenshot details.

---

## 11. Troubleshooting

- **"Could not connect to OpenSet LLM at http://127.0.0.1:8080/v1/chat/completions"**
  Start the local model server first with `openset-llm serve --model 2b --no-webui` and confirm `curl http://127.0.0.1:8080/v1/models` returns JSON.
- **"openset-llm: command not found"**
  Add `$HOME/.local/bin` to your `PATH` (`export PATH="$HOME/.local/bin:$PATH"`) or run `~/.local/bin/openset-llm`.
- **"No selectable text found in this PDF"**
  The uploaded PDF is image-only (scanned). `pypdf` extracts embedded text streams; OCR is not yet included.
- **Microphone button disabled or permission denied**
  Ensure you opened the app at `http://127.0.0.1:5000` or `http://localhost:5000` (browsers allow `getUserMedia` on localhost secure origins) and that `models/stt/tiny.en/model.bin` exists (run `./scripts/setup.sh`).
- **Speaker button blocked on Auto-Speak**
  Some browsers block automatic audio playback until you interact with the page; click **Speak** directly on the message once to allow playback.

---

## 12. License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
OpenSet-LLM and the Bonsai model weights are maintained separately by OpenSet Labs / PrismML under their respective licenses.
