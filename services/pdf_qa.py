from __future__ import annotations

import hashlib
import io
import math
import os
import re
from collections import Counter
from typing import Any

from pypdf import PdfReader

from services.ocr import extract_pdf_with_ocr

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "what", "which", "who", "whom", "this", "these",
    "those", "can", "could", "would", "should", "do", "does", "did", "have",
    "had", "how", "when", "where", "why", "or", "not", "but", "if", "into",
    "about", "tell", "me", "please", "explain", "summarize", "document", "pdf",
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
SECTION_QUERY_RE = re.compile(
    r"\b(?:task|exp(?:eriment)?|exercise|lab|chapter|section|unit|module|part|question|q)\s*[-:.#]?\s*(\d+)\b",
    re.IGNORECASE,
)
TOC_LINE_RE = re.compile(r"^\s*\d+\.\s+.{5,90}$", re.MULTILINE)


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall((text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _is_toc_like(content: str) -> bool:
    """Detect Table-of-Contents / List-of-Experiments index chunks so content pages rank higher."""
    low = (content or "").lower()
    if "list of experiments" in low or "table of contents" in low:
        return True
    numbered_lines = len(TOC_LINE_RE.findall(content or ""))
    if numbered_lines >= 4 and len(content or "") < 900:
        return True
    return False


def extract_pdf_pages(pdf_bytes: bytes, allow_ocr: bool = True) -> list[dict[str, Any]]:
    """Extract cleaned text per page from raw PDF bytes (using OCR fallback for scanned pages)."""
    if allow_ocr:
        return extract_pdf_with_ocr(pdf_bytes)["pages"]

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = re.sub(r"[ \t]+", " ", raw)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if cleaned:
            pages.append({"page_number": idx, "text": cleaned, "source_type": "text"})
    return pages


def compute_chunk_hash(text: str) -> str:
    """Compute stable SHA-256 hash of normalized chunk text to avoid duplicate embeddings."""
    normalized = re.sub(r"\s+", " ", (text or "").strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 750,
    overlap: int = 120,
) -> list[dict[str, Any]]:
    """Split extracted PDF pages into overlapping chunks for offline retrieval."""
    chunks: list[dict[str, Any]] = []
    chunk_idx = 0

    for page in pages:
        page_num = page["page_number"]
        source_type = page.get("source_type", "text")
        text = page["text"]
        if len(text) <= chunk_size:
            chunks.append(
                {
                    "page_number": page_num,
                    "chunk_index": chunk_idx,
                    "content": text,
                    "token_count": len(text.split()),
                    "source_type": source_type,
                    "content_hash": compute_chunk_hash(text),
                }
            )
            chunk_idx += 1
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(text_len, start + chunk_size)
            if end < text_len:
                # Prefer breaking on paragraph or sentence boundary
                split_at = max(
                    text.rfind("\n\n", start + chunk_size // 2, end),
                    text.rfind(". ", start + chunk_size // 2, end),
                    text.rfind("\n", start + chunk_size // 2, end),
                    text.rfind(" ", start + chunk_size // 2, end),
                )
                if split_at > start:
                    end = split_at + 1

            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    {
                        "page_number": page_num,
                        "chunk_index": chunk_idx,
                        "content": piece,
                        "token_count": len(piece.split()),
                        "source_type": source_type,
                        "content_hash": compute_chunk_hash(piece),
                    }
                )
                chunk_idx += 1

            if end >= text_len:
                break
            start = max(start + 1, end - overlap)

    return chunks


def rank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Rank chunks using offline BM25 + exact-phrase boosting."""
    if not chunks:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        # Generic query like "summarize this PDF": return earliest chunks across document
        return [
            {
                **ch,
                "score": 1.0,
                "excerpt": ch["content"][:220] + ("..." if len(ch["content"]) > 220 else ""),
            }
            for ch in chunks[:top_k]
        ]

    doc_tokens_list = [tokenize(ch["content"]) for ch in chunks]
    num_docs = len(chunks)
    avg_len = sum(len(t) for t in doc_tokens_list) / max(1, num_docs)
    df: Counter[str] = Counter()
    for tokens in doc_tokens_list:
        df.update(set(tokens))

    k1 = 1.5
    b = 0.75
    query_lower = query.lower().strip()
    scored: list[tuple[float, dict[str, Any]]] = []

    for ch, doc_tokens in zip(chunks, doc_tokens_list):
        if not doc_tokens:
            continue
        tf = Counter(doc_tokens)
        doc_len = len(doc_tokens)
        score = 0.0
        for qt in query_tokens:
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (num_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_len)))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        content_lower = ch["content"].lower()
        if len(query_lower) >= 6 and query_lower in content_lower:
            score += 2.5

        # Boost adjacent query bigrams (e.g. "task 10", "gradient descent", "paid leave")
        for idx in range(len(query_tokens) - 1):
            bigram = f"{query_tokens[idx]} {query_tokens[idx + 1]}"
            if bigram in content_lower:
                score += 3.0

        # Expand section/experiment/task number references (e.g. "task 10" <-> "experiment no.: 10")
        for num in SECTION_QUERY_RE.findall(query_lower):
            if re.search(
                rf"\b(?:experiment(?:\s+no\.?)?|task|exp|exercise|lab|chapter|section|unit|module)\s*[:.#-]?\s*{re.escape(num)}\b",
                content_lower,
            ):
                score += 6.0

        if score > 0 and _is_toc_like(ch["content"]):
            score *= 0.45

        if score > 0:
            scored.append((score, ch))

    if not scored:
        # Fallback to leading chunks when user asks broad summary questions
        return [
            {
                **ch,
                "score": 0.1,
                "excerpt": ch["content"][:220] + ("..." if len(ch["content"]) > 220 else ""),
            }
            for ch in chunks[: min(top_k, 3)]
        ]

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results: list[dict[str, Any]] = []
    for score, ch in scored[:top_k]:
        results.append(
            {
                "id": ch.get("id"),
                "document_id": ch["document_id"],
                "filename": ch["filename"],
                "page_number": ch["page_number"],
                "chunk_index": ch["chunk_index"],
                "source_type": ch.get("source_type", "text"),
                "content": ch["content"],
                "excerpt": ch["content"][:220] + ("..." if len(ch["content"]) > 220 else ""),
                "score": round(score, 3),
            }
        )
    return results


def hybrid_rank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    vector_scores: dict[int, float] | None = None,
    top_k: int = 4,
    bm25_weight: float | None = None,
    vector_weight: float | None = None,
    ensure_doc_diversity: bool = True,
) -> list[dict[str, Any]]:
    """Combine preserved BM25 keyword scores with semantic FAISS vector similarity."""
    if not chunks:
        return []

    bw = bm25_weight if bm25_weight is not None else float(os.environ.get("HYBRID_BM25_WEIGHT", "0.45"))
    vw = vector_weight if vector_weight is not None else float(os.environ.get("HYBRID_VECTOR_WEIGHT", "0.55"))

    # Get full BM25 candidate ranking across all chunks (preserving existing BM25 implementation)
    bm25_ranked = rank_chunks(query, chunks, top_k=len(chunks))
    if not vector_scores:
        return bm25_ranked[:top_k]

    bm25_by_key: dict[tuple[str, int, int], float] = {}
    bm25_rank_by_key: dict[tuple[str, int, int], int] = {}
    max_bm25 = 0.0
    for rank_idx, item in enumerate(bm25_ranked, start=1):
        key = (str(item["document_id"]), int(item["page_number"]), int(item["chunk_index"]))
        sc = float(item.get("score") or 0.0)
        bm25_by_key[key] = sc
        bm25_rank_by_key[key] = rank_idx
        if sc > max_bm25:
            max_bm25 = sc

    # Rank vector scores
    vec_sorted = sorted(vector_scores.items(), key=lambda kv: kv[1], reverse=True)
    vec_rank_by_id = {int(cid): idx for idx, (cid, _) in enumerate(vec_sorted, start=1)}

    rrf_k = 60.0
    combined: list[tuple[float, dict[str, Any], dict[str, float]]] = []
    for ch in chunks:
        cid = ch.get("id")
        key = (str(ch["document_id"]), int(ch["page_number"]), int(ch["chunk_index"]))

        bm25_raw = bm25_by_key.get(key, 0.0)
        bm25_norm = (bm25_raw / max_bm25) if max_bm25 > 0 else 0.0
        bm25_rrf = (1.0 / (rrf_k + bm25_rank_by_key[key])) if key in bm25_rank_by_key else 0.0

        vec_raw = float(vector_scores.get(int(cid), 0.0)) if cid is not None else 0.0
        # Cosine similarity for normalized embeddings typically spans [-1, 1] -> clamp [0, 1]
        vec_norm = max(0.0, min(1.0, vec_raw))
        vec_rrf = (1.0 / (rrf_k + vec_rank_by_id[int(cid)])) if cid is not None and int(cid) in vec_rank_by_id else 0.0

        hybrid_score = (bw * (0.7 * bm25_norm + 0.3 * (bm25_rrf * rrf_k))) + (
            vw * (0.7 * vec_norm + 0.3 * (vec_rrf * rrf_k))
        )
        if hybrid_score > 0 and _is_toc_like(ch.get("content", "")):
            hybrid_score *= 0.65
        if hybrid_score > 0:
            combined.append(
                (
                    hybrid_score,
                    ch,
                    {
                        "bm25": round(bm25_raw, 3),
                        "vector": round(vec_raw, 3),
                    },
                )
            )

    if not combined:
        return bm25_ranked[:top_k]

    combined.sort(key=lambda t: t[0], reverse=True)

    # Optionally ensure multi-document representation when multiple PDFs are queried
    chosen: list[tuple[float, dict[str, Any], dict[str, float]]] = []
    doc_ids_present = {str(ch["document_id"]) for ch in chunks}
    if ensure_doc_diversity and len(doc_ids_present) > 1 and top_k >= len(doc_ids_present):
        seen_docs: set[str] = set()
        used_keys: set[tuple[str, int, int]] = set()
        for entry in combined:
            doc_id = str(entry[1]["document_id"])
            key = (doc_id, int(entry[1]["page_number"]), int(entry[1]["chunk_index"]))
            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                used_keys.add(key)
                chosen.append(entry)
                if len(chosen) >= top_k:
                    break
        for entry in combined:
            if len(chosen) >= top_k:
                break
            key = (str(entry[1]["document_id"]), int(entry[1]["page_number"]), int(entry[1]["chunk_index"]))
            if key not in used_keys:
                used_keys.add(key)
                chosen.append(entry)
        chosen.sort(key=lambda t: t[0], reverse=True)
    else:
        chosen = combined[:top_k]

    results: list[dict[str, Any]] = []
    for score, ch, detail in chosen:
        results.append(
            {
                "id": ch.get("id"),
                "document_id": ch["document_id"],
                "filename": ch["filename"],
                "page_number": ch["page_number"],
                "chunk_index": ch["chunk_index"],
                "source_type": ch.get("source_type", "text"),
                "content": ch["content"],
                "excerpt": ch["content"][:220] + ("..." if len(ch["content"]) > 220 else ""),
                "score": round(score, 3),
                "bm25_score": detail["bm25"],
                "vector_score": detail["vector"],
            }
        )
    return results


def build_rag_system_addition(sources: list[dict[str, Any]], max_chars: int = 3400) -> str:
    """Format retrieved PDF excerpts into a rich context block for OpenSet-LLM."""
    if not sources:
        return ""

    blocks: list[str] = []
    used = 0
    for idx, src in enumerate(sources, start=1):
        header = f"[Source {idx}: {src['filename']} · p.{src['page_number']}]"
        body = src["content"].strip()
        entry = f"{header}\n{body}"
        if used + len(entry) > max_chars and blocks:
            break
        blocks.append(entry)
        used += len(entry)

    joined = "\n\n".join(blocks)
    return (
        "Use the following local PDF excerpts to give a clear, thorough, and well-structured answer "
        "(include relevant steps, definitions, and details from the excerpts). "
        "Cite sources by their exact number like [Source 1] or [Source 2]. "
        "If the answer is not present in the excerpts, say so clearly.\n\n"
        f"{joined}"
    )


def build_rag_user_context(
    sources: list[dict[str, Any]],
    user_question: str,
    max_chars: int = 3400,
) -> str:
    """Attach retrieved PDF excerpts to the final user prompt so messages[0] stays KV-cached."""
    context_block = build_rag_system_addition(sources, max_chars=max_chars)
    if not context_block:
        return user_question
    return f"{context_block}\n\nQuestion: {user_question}"
