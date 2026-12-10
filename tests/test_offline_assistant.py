import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import app as chatbot_app
from services.storage import LocalStorage


def build_minimal_pdf(text_lines: list[str]) -> bytes:
    """Create a valid single-page PDF in memory without external libraries."""
    escaped_ops = ["BT", "/F1 12 Tf", "50 740 Td", "16 TL"]
    for idx, line in enumerate(text_lines):
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx == 0:
            escaped_ops.append(f"({safe}) Tj")
        else:
            escaped_ops.append(f"T* ({safe}) Tj")
    escaped_ops.append("ET")
    stream_data = "\n".join(escaped_ops).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1")
        + stream_data
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return buf.getvalue()


def parse_sse_events(raw_bytes: bytes) -> list[tuple[str, dict]]:
    events = []
    text = raw_bytes.decode("utf-8")
    for frame in text.split("\n\n"):
        if not frame.strip():
            continue
        ev_type = "message"
        data_lines = []
        for ln in frame.split("\n"):
            if ln.startswith("event:"):
                ev_type = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].strip())
        if data_lines:
            events.append((ev_type, json.loads("\n".join(data_lines))))
    return events


def assert_no_external_assets():
    base = Path(chatbot_app.BASE_DIR)
    for rel in ["templates/index.html", "static/css/style.css", "static/js/app.js"]:
        content = (base / rel).read_text(encoding="utf-8")
        urls = re.findall(r"https?://[^\s'\"<>)]+", content)
        assert not urls, f"Unexpected external URLs in {rel}: {urls}"
    print("[PASS] Zero external URLs / CDNs / remote assets in frontend")


def run_all_tests():
    assert_no_external_assets()

    with tempfile.TemporaryDirectory() as tmpdir:
        chatbot_app.storage = LocalStorage(Path(tmpdir) / "test_assistant.db")
        client = chatbot_app.app.test_client()

        # 1. Index & Health
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert b"offGrid" in r_index.data

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        health = r_health.get_json()
        assert health["backend"] == "ok"
        assert health["llm_online"] is True, f"LLM offline: {health}"
        assert health["voice"]["stt"]["available"] is True
        assert health["voice"]["tts"]["available"] is True
        print(f"[PASS] /api/health online: model={health['model']}")

        # 2. Conversation CRUD + Legacy Import
        r_imp = client.post(
            "/api/conversations/import",
            json={
                "conversations": [
                    {
                        "id": "legacy-1",
                        "title": "Legacy Chat",
                        "messages": [{"role": "user", "content": "Hello old chat"}],
                    }
                ]
            },
        )
        assert r_imp.status_code == 200 and r_imp.get_json()["imported"] == 1

        r_create = client.post("/api/conversations", json={"title": "Test Workspace"})
        assert r_create.status_code == 201
        conv_id = r_create.get_json()["conversation"]["id"]

        r_patch = client.patch(
            f"/api/conversations/{conv_id}",
            json={"title": "Renamed Workspace", "pinned": True},
        )
        assert r_patch.status_code == 200
        assert r_patch.get_json()["conversation"]["pinned"] is True
        assert r_patch.get_json()["conversation"]["title"] == "Renamed Workspace"

        r_search = client.get("/api/conversations?q=Legacy")
        assert len(r_search.get_json()["conversations"]) == 1
        print("[PASS] Conversation CRUD, pin, rename, search, and legacy import")

        # 3. Backwards-compatible /api/chat
        r_chat = client.post("/api/chat", json={"message": "Reply with the word OK only.", "max_tokens": 16})
        assert r_chat.status_code == 200, r_chat.data
        chat_data = r_chat.get_json()
        assert isinstance(chat_data["reply"], str) and len(chat_data["reply"].strip()) > 0
        print(f"[PASS] /api/chat backwards compatible: {chat_data['reply']!r}")

        # 4. Streaming /api/chat/stream
        r_stream = client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "persist": True,
                "message": "Count from 1 to 3.",
                "max_tokens": 32,
            },
        )
        assert r_stream.status_code == 200
        events = parse_sse_events(r_stream.data)
        event_names = [e[0] for e in events]
        assert "meta" in event_names and "delta" in event_names and "done" in event_names, event_names
        done_payload = next(p for name, p in events if name == "done")
        assert done_payload["metrics"]["tokens_per_sec"] > 0
        print(
            f"[PASS] /api/chat/stream SSE: {len([e for e in events if e[0] == 'delta'])} deltas, "
            f"{done_payload['metrics']['tokens_per_sec']} tok/s"
        )

        # 5. PDF Upload & Grounded Document QA
        pdf_bytes = build_minimal_pdf(
            [
                "Project Nebula Specification Document",
                "The secret offline verification code for Project Nebula is ZEBRA-4096.",
                "All embeddings and BM25 document chunks remain strictly on localhost.",
            ]
        )
        r_pdf = client.post(
            "/api/documents/upload",
            data={
                "conversation_id": conv_id,
                "file": (io.BytesIO(pdf_bytes), "nebula_spec.pdf"),
            },
            content_type="multipart/form-data",
        )
        assert r_pdf.status_code == 201, r_pdf.data
        doc_info = r_pdf.get_json()["document"]
        assert doc_info["page_count"] == 1 and doc_info["chunk_count"] >= 1

        r_qa = client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv_id,
                "persist": True,
                "use_documents": True,
                "message": "What is the secret offline verification code for Project Nebula?",
                "max_tokens": 64,
            },
        )
        assert r_qa.status_code == 200
        qa_events = parse_sse_events(r_qa.data)
        qa_done = next(p for name, p in qa_events if name == "done")
        assert len(qa_done["sources"]) >= 1
        assert "ZEBRA-4096" in qa_done["reply"], f"Unexpected QA reply: {qa_done['reply']!r}"
        print(f"[PASS] PDF Upload & Grounded QA cited {qa_done['sources'][0]['filename']} -> ZEBRA-4096")

        # 6. Export Markdown
        r_exp = client.get(f"/api/conversations/{conv_id}/export?format=markdown")
        assert r_exp.status_code == 200 and b"ZEBRA-4096" in r_exp.data
        print("[PASS] Markdown conversation export")

        # 7. Voice TTS & STT Round-Trip (offline)
        r_tts = client.post(
            "/api/voice/synthesize",
            json={"text": "**Testing** local `Piper` voice synthesis.", "speed": 1.0},
        )
        assert r_tts.status_code == 200 and r_tts.mimetype == "audio/wav"
        assert r_tts.data[:4] == b"RIFF"

        r_stt = client.post(
            "/api/voice/transcribe",
            data={"audio": (io.BytesIO(r_tts.data), "tts_roundtrip.wav")},
            content_type="multipart/form-data",
        )
        assert r_stt.status_code == 200, r_stt.data
        stt_data = r_stt.get_json()
        assert "voice" in stt_data["text"].lower() or "piper" in stt_data["text"].lower(), stt_data
        print(f"[PASS] Local TTS -> STT round-trip: {stt_data['text']!r}")

        # 8. Performance Dashboard /api/metrics
        r_metrics = client.get("/api/metrics")
        assert r_metrics.status_code == 200
        metrics_data = r_metrics.get_json()
        assert metrics_data["summary"]["llm_runs"] >= 3
        assert metrics_data["system"]["ram_total_gb"] > 0
        assert metrics_data["documents"]["document_count"] == 1
        print(
            f"[PASS] /api/metrics: avg_tps={metrics_data['summary']['avg_tokens_per_sec']}, "
            f"ram={metrics_data['system']['ram_used_gb']}/{metrics_data['system']['ram_total_gb']}GB"
        )


if __name__ == "__main__":
    run_all_tests()
