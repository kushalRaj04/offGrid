from __future__ import annotations

import io
import math
import re
from collections import Counter
from typing import Any

from pypdf import PdfReader

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "what", "which", "who", "whom", "this", "these",
    "those", "can", "could", "would", "should", "do", "does", "did", "have",
    "had", "how", "when", "where", "why", "or", "not", "but", "if", "into",
    "about", "tell", "me", "please", "explain", "summarize", "document", "pdf",
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall((text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def extract_pdf_pages(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Extract cleaned text per page from raw PDF bytes."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = re.sub(r"[ \t]+", " ", raw)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if cleaned:
            pages.append({"page_number": idx, "text": cleaned})
    return pages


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
        text = page["text"]
        if len(text) <= chunk_size:
            chunks.append(
                {
                    "page_number": page_num,
                    "chunk_index": chunk_idx,
                    "content": text,
                    "token_count": len(text.split()),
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
                "document_id": ch["document_id"],
                "filename": ch["filename"],
                "page_number": ch["page_number"],
                "chunk_index": ch["chunk_index"],
                "content": ch["content"],
                "excerpt": ch["content"][:220] + ("..." if len(ch["content"]) > 220 else ""),
                "score": round(score, 3),
            }
        )
    return results


def build_rag_system_addition(sources: list[dict[str, Any]], max_chars: int = 1350) -> str:
    """Format retrieved PDF excerpts into a compact context block for OpenSet-LLM."""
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
        "Use the following local PDF excerpts to answer accurately and cite [Source N]. "
        "If the answer is not present, say so clearly.\n\n"
        f"{joined}"
    )


def build_rag_user_context(
    sources: list[dict[str, Any]],
    user_question: str,
    max_chars: int = 1350,
) -> str:
    """Attach retrieved PDF excerpts to the final user prompt so messages[0] stays KV-cached."""
    context_block = build_rag_system_addition(sources, max_chars=max_chars)
    if not context_block:
        return user_question
    return f"{context_block}\n\nQuestion: {user_question}"
