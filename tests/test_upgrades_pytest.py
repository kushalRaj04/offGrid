import io
import json
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf
from PIL import Image, ImageDraw
import pytest

import pytesseract
import app as chatbot_app
from services.math_tool import extract_and_evaluate_prompt, safe_evaluate
from services.memory import ConversationMemoryManager
from services.ocr import _prepare_image_for_ocr, extract_image_with_ocr, extract_pdf_with_ocr
from services.pdf_export import generate_conversation_pdf
from services.pdf_qa import build_rag_system_addition, chunk_pages, hybrid_rank_chunks, rank_chunks
from services.storage import LocalStorage
from services.summarizer import detect_sections_from_chunks, summarize_documents
from services.vector_store import LocalVectorStore
from services.voice import clean_text_for_speech


def _make_pdf_bytes(pages_spec: list[tuple[str, str]]) -> bytes:
    """Create a synthetic PDF where each item is ('text' | 'image', content)."""
    doc = pymupdf.open()
    for kind, content in pages_spec:
        page = doc.new_page()
        if kind == "text":
            page.insert_text((72, 72), content)
        else:
            img = Image.new("RGB", (500, 140), "white")
            draw = ImageDraw.Draw(img)
            draw.text((20, 40), content)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            page.insert_image(pymupdf.Rect(50, 50, 450, 190), stream=buf.getvalue())
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.fixture()
def isolated_env(tmp_path):
    orig_storage = chatbot_app.storage
    orig_vs = chatbot_app.vector_store
    orig_mem = chatbot_app.memory_manager

    test_storage = LocalStorage(tmp_path / "test_offgrid.db")
    test_vs = LocalVectorStore(
        model_dir=Path(chatbot_app.BASE_DIR) / "models" / "embeddings" / "bge-small-en-v1.5",
        index_path=tmp_path / "faiss" / "chunks.index",
    )
    test_mem = ConversationMemoryManager(storage=test_storage, recent_window=4, summarize_step=2)

    chatbot_app.storage = test_storage
    chatbot_app.vector_store = test_vs
    chatbot_app.memory_manager = test_mem

    client = chatbot_app.app.test_client()
    yield client, test_storage, test_vs, test_mem

    chatbot_app.storage = orig_storage
    chatbot_app.vector_store = orig_vs
    chatbot_app.memory_manager = orig_mem


def test_zero_external_urls_in_frontend():
    base = Path(chatbot_app.BASE_DIR)
    for rel in ["templates/index.html", "static/css/style.css", "static/js/app.js"]:
        text = (base / rel).read_text(encoding="utf-8")
        urls = re.findall(r"https?://[^\s'\"<>)]+", text)
        assert not urls, f"External URLs found in {rel}: {urls}"


def test_ocr_mixed_pdf_and_image_preserves_pages():
    mixed_pdf = _make_pdf_bytes(
        [
            ("text", "Page one selectable text about offGrid local architecture and SQLite WAL."),
            ("image", "SCANNED PAGE TWO"),
        ]
    )
    with patch("services.ocr._ocr_pil_image", return_value="Scanned page two OCR extracted text."):
        res = extract_pdf_with_ocr(mixed_pdf)
        assert res["page_count"] == 2
        assert res["text_pages"] == 1
        assert res["ocr_pages"] == 1
        assert res["extraction_method"] == "hybrid"
        assert [p["page_number"] for p in res["pages"]] == [1, 2]
        assert res["pages"][0]["source_type"] == "text"
        assert res["pages"][1]["source_type"] == "ocr"

    img = Image.new("RGB", (200, 80), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with patch("services.ocr._resolve_tesseract_cmd", return_value="/usr/bin/tesseract"), patch(
        "services.ocr._ocr_pil_image", return_value="Receipt total 42"
    ):
        img_res = extract_image_with_ocr(buf.getvalue())
        assert img_res["ocr_pages"] == 1
        assert img_res["pages"][0]["text"] == "Receipt total 42"


def test_ocr_image_heavy_garbled_and_missing_tesseract_warning():
    # Page with short header (>=30 chars) PLUS a large embedded image must still run OCR
    doc = pymupdf.open()
    pg1 = doc.new_page()
    pg1.insert_text((72, 40), "Scanned with CamScanner Page 1 of 1")
    img = Image.new("RGB", (600, 600), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    pg1.insert_image(pymupdf.Rect(30, 80, 560, 750), stream=buf.getvalue())
    pdf_with_header_and_scan = doc.tobytes()
    doc.close()

    with patch("services.ocr._ocr_pil_image", return_value="Full scanned document body extracted by OCR."):
        res = extract_pdf_with_ocr(pdf_with_header_and_scan)
        assert res["ocr_pages"] == 1
        assert "Full scanned document body extracted by OCR." in res["pages"][0]["text"]

    # Garbled CID text must trigger OCR fallback
    garbled_pdf = _make_pdf_bytes([("text", "(cid:12)(cid:34)(cid:56)(cid:78) broken font encoding")])
    with patch("services.ocr._ocr_pil_image", return_value="Clean OCR text"):
        res_garbled = extract_pdf_with_ocr(garbled_pdf)
        assert res_garbled["ocr_pages"] == 1
        assert res_garbled["pages"][0]["text"] == "Clean OCR text"

    # Mixed PDF with missing Tesseract must surface ocr_warning instead of silently skipping
    mixed_pdf = _make_pdf_bytes(
        [
            ("text", "Page one selectable text about offGrid local architecture and SQLite WAL."),
            ("image", "SCANNED PAGE TWO"),
        ]
    )
    with patch("services.ocr._ocr_pil_image", side_effect=pytesseract.TesseractNotFoundError()):
        res_warn = extract_pdf_with_ocr(mixed_pdf)
        assert res_warn["text_pages"] == 1
        assert res_warn["ocr_pages"] == 0
        assert res_warn["ocr_warning"]

    # Transparent RGBA image must composite onto white rather than black
    rgba = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    prepared = _prepare_image_for_ocr(rgba)
    assert prepared.mode == "L"
    assert prepared.getpixel((50, 50)) >= 250


def test_vector_search_dedup_persistence_and_hybrid_rag(isolated_env):
    _, storage, vs, _ = isolated_env
    conv = storage.create_conversation(title="Hybrid Test")

    pages_a = [
        {"page_number": 1, "text": "Neural networks use backpropagation and gradient descent.", "source_type": "text"},
        {"page_number": 2, "text": "FAISS stores normalized dense vectors on disk for fast similarity lookup.", "source_type": "text"},
    ]
    chunks_a = chunk_pages(pages_a)
    storage.save_document("doc-a", conv["id"], "ml_notes.pdf", 500, 2, chunks_a, 130)
    db_chunks_a = storage.get_chunks_for_search(document_ids=["doc-a"])
    stats_a = vs.index_chunks(db_chunks_a, storage)
    assert stats_a == {"total": 2, "encoded": 2, "reused": 0}

    # Uploading identical content in another document must reuse cached embeddings
    storage.save_document("doc-b", conv["id"], "ml_copy.pdf", 500, 2, chunks_a, 130)
    db_chunks_b = storage.get_chunks_for_search(document_ids=["doc-b"])
    stats_b = vs.index_chunks(db_chunks_b, storage)
    assert stats_b == {"total": 2, "encoded": 0, "reused": 2}

    all_chunks = storage.get_chunks_for_search(conv["id"])
    bm25_only = rank_chunks("gradient descent", all_chunks, top_k=2)
    assert bm25_only and bm25_only[0]["page_number"] == 1

    vec_scores = vs.search("semantic vector database storage", allowed_chunk_ids={int(c["id"]) for c in all_chunks}, top_k=4)
    hybrid = hybrid_rank_chunks("semantic vector database storage", all_chunks, vector_scores=vec_scores, top_k=2)
    assert hybrid and hybrid[0]["page_number"] == 2
    assert "vector_score" in hybrid[0] and "bm25_score" in hybrid[0]

    # Deleting doc-b removes its vectors while preserving doc-a
    cids_b = storage.get_document_chunk_ids("doc-b")
    removed = vs.remove_chunk_ids(cids_b)
    storage.delete_document("doc-b")
    assert removed == 2
    assert vs.get_status()["indexed_vectors"] == 2


def test_hierarchical_summarizer_and_comparison():
    chunks = []
    for pg in range(1, 9):
        chunks.append(
            {
                "id": pg,
                "document_id": "doc-1" if pg <= 4 else "doc-2",
                "filename": "alpha.pdf" if pg <= 4 else "beta.pdf",
                "page_number": pg if pg <= 4 else pg - 4,
                "chunk_index": pg - 1,
                "content": f"Chapter {pg}: Detailed technical specification item {pg} " + ("data " * 140),
            }
        )

    calls: list[str] = []

    def fake_llm(messages, temp, max_tok):
        calls.append(messages[-1]["content"][:60])
        return f"Synthesized summary output ({len(calls)})."

    # Test map-reduce across a multi-batch document
    res_detailed = summarize_documents(chunks[:4], fake_llm, mode="detailed")
    assert res_detailed["strategy"] == "map_reduce"
    assert res_detailed["batches"] >= 2
    assert res_detailed["summary"]

    # Test study notes & topic focus
    res_notes = summarize_documents(chunks[:2], fake_llm, mode="study_notes")
    assert res_notes["mode"] == "study_notes"

    res_topic = summarize_documents(chunks[:4], fake_llm, mode="topic", topic="specification item 2")
    assert res_topic["mode"] == "topic"

    # Test multi-document comparison
    res_cmp = summarize_documents(chunks, fake_llm, mode="compare")
    assert res_cmp["strategy"] == "per_doc_map_reduce"
    assert set(res_cmp["documents"]) == {"alpha.pdf", "beta.pdf"}

    sections = detect_sections_from_chunks(chunks[:2])
    assert isinstance(sections, list)


def test_conversation_memory_lifecycle(isolated_env):
    client, storage, vs, mem = isolated_env
    conv = storage.create_conversation(title="WSL Setup Discussion")
    for idx in range(7):
        storage.add_message(conv["id"], "user", f"User question {idx} about FAISS and SQLite WAL.")
        storage.add_message(conv["id"], "assistant", f"Assistant answer {idx} explaining local storage.")

    def fake_llm(messages, temp, max_tok):
        return "User discussed FAISS indexing and SQLite WAL concurrency."

    saved = mem.maybe_summarize_conversation(conv["id"], fake_llm)
    assert saved is not None
    assert "FAISS" in saved["summary_text"]
    assert saved["covered_message_count"] == 10  # 14 total - 4 recent_window

    # Second conversation should recall relevant memory from first
    conv2 = storage.create_conversation(title="Followup")
    prepared, meta = mem.prepare_messages_with_memory(
        [
            {"role": "system", "content": "Base system prompt."},
            {"role": "user", "content": "Remind me how we configured FAISS and SQLite WAL?"},
        ],
        conv2["id"],
        use_memory=True,
        vector_store=vs,
    )
    assert meta is not None and meta["related_count"] >= 1
    assert prepared[0]["content"] == "Base system prompt."  # KV cache preserved!

    # API memory GET & DELETE
    r_get = client.get(f"/api/conversations/{conv['id']}/memory")
    assert r_get.status_code == 200 and r_get.get_json()["memory"]["summary_text"]
    r_del = client.delete(f"/api/conversations/{conv['id']}/memory")
    assert r_del.status_code == 200 and r_del.get_json()["cleared"] is True


def test_api_multi_pdf_async_search_compare_and_export(isolated_env):
    client, storage, _, _ = isolated_env
    conv = storage.create_conversation(title="Multi PDF Chat")
    cid = conv["id"]

    pdf1 = _make_pdf_bytes([("text", "Alpha Policy: Employees get 25 days paid leave per year.")])
    pdf2 = _make_pdf_bytes([("text", "Beta Policy: Contractors receive 15 days paid leave per year.")])

    # Async background upload + polling
    r_async = client.post(
        "/api/documents/upload",
        data={"conversation_id": cid, "async": "true", "file": (io.BytesIO(pdf1), "alpha.pdf")},
        content_type="multipart/form-data",
    )
    assert r_async.status_code == 202
    doc1_id = r_async.get_json()["document"]["id"]
    for _ in range(40):
        st = client.get(f"/api/documents/{doc1_id}/status").get_json()["document"]["status"]
        if st == "ready":
            break
        time.sleep(0.1)
    assert st == "ready"

    # Sync upload for second doc
    r_sync = client.post(
        "/api/documents/upload",
        data={"conversation_id": cid, "file": (io.BytesIO(pdf2), "beta.pdf")},
        content_type="multipart/form-data",
    )
    assert r_sync.status_code == 201
    doc2_id = r_sync.get_json()["document"]["id"]

    # List all documents + search scoped to doc2 only
    r_list = client.get("/api/documents?all=true")
    assert len(r_list.get_json()["documents"]) == 2
    r_search = client.post(
        "/api/documents/search",
        json={"query": "paid leave", "document_ids": [doc2_id], "mode": "hybrid", "top_k": 2},
    )
    matches = r_search.get_json()["matches"]
    assert matches and all(m["document_id"] == doc2_id for m in matches)

    # Compare endpoint using mocked LLM
    with patch("app._call_local_llm", return_value="| Doc | Leave |\n|---|---|\n| Alpha | 25d |\n| Beta | 15d |"):
        r_cmp = client.post(
            "/api/documents/compare",
            json={"conversation_id": cid, "document_ids": [doc1_id, doc2_id]},
        )
        assert r_cmp.status_code == 200
        assert "Alpha" in r_cmp.get_json()["summary"]

    # Export PDF and Markdown
    r_pdf = client.get(f"/api/conversations/{cid}/export")
    assert r_pdf.status_code == 200 and r_pdf.mimetype == "application/pdf"
    assert r_pdf.data.startswith(b"%PDF-1.4")

    r_md = client.get(f"/api/conversations/{cid}/export?format=markdown")
    assert r_md.status_code == 200


def test_chat_stream_math_voice_and_health(isolated_env):
    client, _, _, _ = isolated_env

    # Math AST & TTS speech cleanup
    assert safe_evaluate("15% of 400 + sqrt(81)")["result"] == "69"
    assert extract_and_evaluate_prompt("What is 12 * 12?")[0]["result"] == "144"
    spoken = clean_text_for_speech(r"Result: $\frac{1}{2}$")
    assert "$" not in spoken and "1 over 2" in spoken

    # Health includes OCR, vector_store, and voice voices
    with patch("app._probe_llm", return_value={"llm_online": True, "llm_status": "online", "model": "openset-llm-2b", "models": ["openset-llm-2b"], "model_meta": {}, "detail": None}):
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.get_json()
        assert "ocr" in h and "vector_store" in h
        assert isinstance(h["voice"]["tts"]["voices"], list)

    # SSE stream compatibility test with mocked upstream LLM
    class _FakeResp:
        ok = True
        status_code = 200

        def iter_lines(self, decode_unicode=True):
            yield 'data: {"model":"openset-llm-2b","choices":[{"delta":{"content":"Hello "}}]}'
            yield 'data: {"choices":[{"delta":{"content":"offline!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}'
            yield "data: [DONE]"

        def close(self):
            pass

    with patch("app.requests.post", return_value=_FakeResp()):
        r_sse = client.post(
            "/api/chat/stream",
            json={"persist": True, "message": "Say hello", "use_memory": False},
        )
        assert r_sse.status_code == 200
        body = r_sse.data.decode("utf-8")
        assert "event: meta" in body and "event: delta" in body and "event: done" in body
        assert "Hello offline!" in body

    # Verify PDF export directly
    pdf_out = generate_conversation_pdf({"title": "Sample", "messages": [{"role": "user", "content": "Hi"}]})
    assert pdf_out.startswith(b"%PDF-1.4")


def test_rag_section_ranking_followup_and_stream_summary(isolated_env):
    client, storage, _, _ = isolated_env
    conv = storage.create_conversation(title="DevOps Lab")
    cid = conv["id"]

    # TOC chunk vs actual Experiment 10 chunk
    chunks = [
        {
            "id": 1,
            "document_id": "lab-1",
            "filename": "lab.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "content": "List of Experiments:\n1. HTML Form\n2. Git\n9. Docker\n10. Install and Explore Selenium for automated testing.\n11. JS testing.",
            "token_count": 22,
        },
        {
            "id": 2,
            "document_id": "lab-1",
            "filename": "lab.pdf",
            "page_number": 28,
            "chunk_index": 1,
            "content": "EXPERIMENT NO.: 10. Install and Explore Selenium for automated testing\nAIM: Install Selenium WebDriver.\nDESCRIPTION: Download ChromeDriver, configure Eclipse IDE, and create WebDriver scripts.",
            "token_count": 26,
        },
    ]
    ranked = rank_chunks("tell me about task 10", chunks, top_k=2)
    assert ranked[0]["page_number"] == 28

    # Follow-up anaphoric query enrichment
    msgs = [
        {"role": "user", "content": "tell me about task 10"},
        {"role": "assistant", "content": "Task 10 covers Selenium."},
        {"role": "user", "content": "explain briefly about this"},
    ]
    enriched = chatbot_app._build_retrieval_query(msgs, 2, "explain briefly about this")
    assert "task 10" in enriched.lower()

    rag_ctx = build_rag_system_addition(ranked)
    assert "[Source N]" not in rag_ctx
    assert "[Source 1" in rag_ctx

    # Upload a PDF and verify /api/documents/summarize/stream saves to chat
    pdf = _make_pdf_bytes([("text", "Experiment 10 details: Install Selenium WebDriver and ChromeDriver.")])
    r_up = client.post(
        "/api/documents/upload",
        data={"conversation_id": cid, "file": (io.BytesIO(pdf), "lab.pdf")},
        content_type="multipart/form-data",
    )
    assert r_up.status_code == 201
    doc_id = r_up.get_json()["document"]["id"]

    with patch("app._call_local_llm", return_value="Detailed summary of Selenium Experiment 10."):
        r_sum_stream = client.post(
            "/api/documents/summarize/stream",
            json={"conversation_id": cid, "document_ids": [doc_id], "mode": "short", "save_to_chat": True},
        )
        assert r_sum_stream.status_code == 200
        body = r_sum_stream.data.decode("utf-8")
        assert "event: progress" in body and "event: done" in body
        assert "Detailed summary of Selenium Experiment 10." in body

    conv_after = client.get(f"/api/conversations/{cid}").get_json()["conversation"]
    assert any("Detailed summary of Selenium Experiment 10." in m["content"] for m in conv_after["messages"])
