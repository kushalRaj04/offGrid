# offGrid Architecture

**offGrid** is a 100% local, privacy-preserving AI workspace designed to run on CPU-only laptops (Linux or Windows WSL2) without cloud APIs, CDNs, or GPU dependencies.

## System Data Flow

```text
Browser (127.0.0.1:5000)
  ├── Chat & SSE Client (static/js/app.js)
  ├── Offline Math & LaTeX Renderer + Code Syntax Highlighter
  ├── Live MediaRecorder STT + Piper Audio Playback
  └── Document Manager, Summary Studio & Performance Dashboard
         │
         ▼
Flask API Gateway (app.py)  [Loopback-only OpenSet-LLM enforcement]
  ├── services/ocr.py          -> pypdf page text -> PyMuPDF (200 DPI grayscale) + Tesseract OCR fallback
  ├── services/pdf_qa.py       -> Overlapping chunker (750/120) + SHA-256 hash + BM25 + Hybrid RRF
  ├── services/vector_store.py -> Sentence-Transformers (bge-small-en-v1.5, local_files_only) + FAISS IndexIDMap2
  ├── services/summarizer.py   -> Hierarchical Map-Reduce (short, detailed, key_points, study_notes, section, topic, compare)
  ├── services/memory.py       -> Rolling conversation summaries + cross-conversation recall
  ├── services/storage.py      -> SQLite WAL (data/assistant.db)
  ├── services/voice.py        -> PyAV AudioResampler + faster-whisper INT8 + multi-voice Piper ONNX
  ├── services/pdf_export.py   -> Pure-Python multi-page PDF 1.4 conversation export
  ├── services/math_tool.py    -> Safe AST scientific expression grounding
  └── services/telemetry.py    -> Host CPU/RAM, Flask RSS, llama-server RSS
         │
         ▼
OpenSet-LLM (http://127.0.0.1:8080/v1/chat/completions)
```

## Storage & Indexing Architecture

### SQLite Tables (`data/assistant.db`, WAL mode, `PRAGMA foreign_keys = ON`)
- `conversations`: Chat metadata, title, pin state, prompt/generation overrides.
- `messages`: Full turn history with persisted `sources_json` and `metrics_json`.
- `documents`: Uploaded PDFs/images with `page_count`, `text_pages`, `ocr_pages`, `extraction_method`, `status`, and `file_hash`.
- `document_chunks`: Extracted text chunks (`page_number`, `chunk_index`, `source_type` `'text' | 'ocr'`, `content_hash`).
- `chunk_embeddings`: Deduplicated `float32` embedding cache keyed by `chunk_id` and indexed by `content_hash`.
- `conversation_memories`: Compacted conversation summaries (`summary_text`, `covered_message_count`, `last_message_id`).
- `telemetry_runs`: Per-run latency, TTFT, `tok/s`, OCR/PDF/STT/TTS execution records.

### Persistent FAISS (`data/faiss/chunks.index`)
- Uses `faiss.IndexIDMap2(faiss.IndexFlatIP(384))` with L2-normalized embeddings so vector IDs map 1:1 to `document_chunks.id`.
- Atomic persistence (`chunks.index.tmp` -> `os.replace`) protected by a `threading.RLock()`.
- Duplicate chunk text (`content_hash`) reuses cached `chunk_embeddings` without re-encoding.
- Document deletion cascades cleanly in SQLite and calls `index.remove_ids(...)` in FAISS.

## Key API Endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/health` | `GET` | Status for OpenSet-LLM, Whisper STT, Piper TTS voices, Tesseract OCR, FAISS, and SQLite |
| `/api/chat`, `/api/chat/stream` | `POST` | Chat completion & SSE streaming with Hybrid RAG, memory injection, and AST math grounding |
| `/api/documents` | `GET` | List documents for a conversation or `?all=true` across workspace |
| `/api/documents/upload` | `POST` | Sync or background (`async=true`) PDF/image ingestion with OCR + FAISS indexing |
| `/api/documents/<id>/status` | `GET` | Poll background OCR/indexing progress |
| `/api/documents/<id>/sections` | `GET` | Detect section/chapter headings in a document |
| `/api/documents/<id>` | `DELETE` | Delete document, SQLite chunks, and FAISS vectors |
| `/api/documents/search` | `POST` | Scoped `hybrid`, `bm25`, or `vector` chunk retrieval |
| `/api/documents/summarize` | `POST` | Hierarchical Map-Reduce summarization (`short`, `detailed`, `key_points`, `study_notes`, `section`, `topic`) |
| `/api/documents/compare` | `POST` | Cross-document structured comparison across 2+ PDFs |
| `/api/conversations/<id>/memory` | `GET`, `DELETE` | Inspect or clear saved conversation memory |
| `/api/conversations/<id>/memory/summarize` | `POST` | Manually compact conversation turns into memory |
| `/api/conversations/<id>/export` | `GET` | Export full chat as PDF (default), Markdown, or JSON |
| `/api/voice/transcribe`, `/api/voice/synthesize` | `POST` | Local STT (with `language`) & TTS (with `voice_id`, `speed`) |
| `/api/metrics` | `GET`, `DELETE` | System telemetry, OCR/FAISS readiness, and run history |
