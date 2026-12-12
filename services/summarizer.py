from __future__ import annotations

import re
from typing import Any, Callable

from services.pdf_qa import hybrid_rank_chunks

LLMCallable = Callable[[list[dict[str, str]], float, int], str]
ProgressCallback = Callable[[dict[str, Any]], None]

SUMMARY_MODES = {
    "short",
    "detailed",
    "key_points",
    "study_notes",
    "section",
    "topic",
    "compare",
}

_MODE_INSTRUCTIONS: dict[str, str] = {
    "short": (
        "Write a clear, concise executive summary (1 short overview paragraph + 4-6 crisp bullet points). "
        "Cite page numbers like [filename · p.X] where appropriate."
    ),
    "detailed": (
        "Write a comprehensive, well-structured summary organized with Markdown headings covering all major themes, "
        "arguments, methods, and conclusions. Cite page numbers like [filename · p.X]."
    ),
    "key_points": (
        "Extract the most important key points, facts, numbers, and takeaways as a clean bulleted list grouped by theme. "
        "Cite [filename · p.X] for each point."
    ),
    "study_notes": (
        "Create structured study notes with these sections:\n"
        "### Core Concepts\n### Key Definitions & Facts\n### Important Takeaways\n### Quick Review Questions (3-5 questions with brief answers)\n"
        "Cite [filename · p.X] throughout."
    ),
    "section": (
        "Summarize this specific section/chapter accurately, preserving technical details, sequence of ideas, and page citations [filename · p.X]."
    ),
    "topic": (
        "Synthesize a focused summary strictly about the requested topic using only the provided excerpts, "
        "citing [filename · p.X] for every key claim."
    ),
    "compare": (
        "Compare the documents clearly using:\n"
        "1. A concise Markdown comparison table (Dimensions/Criteria vs each document).\n"
        "2. Key similarities.\n"
        "3. Key differences & unique insights.\n"
        "Cite [filename · p.X] accurately."
    ),
}


def detect_sections_from_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Heuristically identify section/chapter boundaries from chunk headings and page numbers."""
    sections: list[dict[str, Any]] = []
    heading_re = re.compile(
        r"^(?:chapter\s+\d+|section\s+\d+(?:\.\d+)*|\d+(?:\.\d+)?\s+[A-Z][^\n]{3,60}|[A-Z][A-Z0-9\s\-:]{4,50})$"
    )
    seen_titles: set[str] = set()

    for ch in chunks:
        for raw_line in (ch.get("content") or "").splitlines()[:4]:
            line = raw_line.strip()
            if 4 <= len(line) <= 72 and heading_re.match(line):
                key = f"{ch['document_id']}:{line.lower()}"
                if key not in seen_titles:
                    seen_titles.add(key)
                    sections.append(
                        {
                            "document_id": ch["document_id"],
                            "filename": ch.get("filename", "document.pdf"),
                            "title": line,
                            "page_number": int(ch["page_number"]),
                        }
                    )
    return sections[:40]


def _batch_chunks(
    chunks: list[dict[str, Any]],
    max_batch_chars: int = 2500,
    max_batches: int = 10,
) -> list[list[dict[str, Any]]]:
    """Group ordered chunks into context-safe batches."""
    if not chunks:
        return []

    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0

    for ch in chunks:
        text = (ch.get("content") or "").strip()
        if not text:
            continue
        entry_len = len(text) + 40
        if current and current_chars + entry_len > max_batch_chars:
            batches.append(current)
            current = [ch]
            current_chars = entry_len
        else:
            current.append(ch)
            current_chars += entry_len

    if current:
        batches.append(current)

    # Cap total batches evenly if a massive 200-page PDF is uploaded on a small CPU laptop
    if len(batches) > max_batches:
        step = len(batches) / float(max_batches)
        sampled = [batches[int(i * step)] for i in range(max_batches)]
        return sampled

    return batches


def _format_chunk_batch(batch: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for ch in batch:
        fname = ch.get("filename", "document.pdf")
        pg = ch.get("page_number", "?")
        parts.append(f"[{fname} · p.{pg}]\n{ch['content'].strip()}")
    return "\n\n".join(parts)


def filter_chunks_for_summary(
    chunks: list[dict[str, Any]],
    *,
    mode: str,
    topic: str = "",
    section_query: str = "",
    page_start: int | None = None,
    page_end: int | None = None,
    vector_scores: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """Select relevant chunks for section/topic/page-range summaries."""
    filtered = list(chunks)

    if page_start is not None:
        filtered = [c for c in filtered if int(c["page_number"]) >= page_start]
    if page_end is not None:
        filtered = [c for c in filtered if int(c["page_number"]) <= page_end]

    if mode == "section" and section_query.strip():
        q_low = section_query.strip().lower()
        exact = [c for c in filtered if q_low in (c.get("content") or "").lower()]
        if exact:
            # Include surrounding chunks on matching pages for full section context
            match_pages = {(c["document_id"], int(c["page_number"])) for c in exact}
            filtered = [
                c for c in filtered if (c["document_id"], int(c["page_number"])) in match_pages
            ]
        else:
            filtered = hybrid_rank_chunks(section_query, filtered, vector_scores=vector_scores, top_k=8)

    elif mode == "topic" and topic.strip():
        filtered = hybrid_rank_chunks(topic, filtered, vector_scores=vector_scores, top_k=8)

    return filtered


def _reduce_texts(
    texts: list[str],
    llm_call: LLMCallable,
    instruction: str,
    max_input_chars: int = 3400,
    max_output_tokens: int = 1100,
    on_progress: ProgressCallback | None = None,
) -> str:
    """Hierarchically combine intermediate summaries if they exceed the local LLM context window."""
    joined = "\n\n---\n\n".join(texts)
    if len(joined) <= max_input_chars:
        if on_progress:
            on_progress({"stage": "reduce", "step": 1, "total": 1})
        messages = [
            {
                "role": "system",
                "content": "You synthesize partial document notes into a clean, accurate final output. Preserve all cited page numbers.",
            },
            {
                "role": "user",
                "content": f"{instruction}\n\nNotes to combine:\n\n{joined}",
            },
        ]
        return llm_call(messages, 0.3, max_output_tokens).strip()

    # Hierarchical folding when intermediate notes exceed context budget
    groups: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for item in texts:
        if cur and cur_len + len(item) + 10 > max_input_chars:
            groups.append(cur)
            cur = [item]
            cur_len = len(item)
        else:
            cur.append(item)
            cur_len += len(item) + 10
    if cur:
        groups.append(cur)

    folded: list[str] = []
    for idx, grp in enumerate(groups, start=1):
        if on_progress:
            on_progress({"stage": "reduce_fold", "step": idx, "total": len(groups)})
        messages = [
            {
                "role": "system",
                "content": "Merge these partial notes concisely while retaining every important fact and [filename · p.X] citation.",
            },
            {
                "role": "user",
                "content": "\n\n---\n\n".join(grp),
            },
        ]
        folded.append(llm_call(messages, 0.25, 520).strip())

    return _reduce_texts(
        folded,
        llm_call,
        instruction,
        max_input_chars=max_input_chars,
        max_output_tokens=max_output_tokens,
        on_progress=on_progress,
    )


def summarize_documents(
    chunks: list[dict[str, Any]],
    llm_call: LLMCallable,
    *,
    mode: str = "short",
    topic: str = "",
    section_query: str = "",
    page_start: int | None = None,
    page_end: int | None = None,
    vector_scores: dict[int, float] | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run single-pass or hierarchical map-reduce summarization respecting local context limits."""
    norm_mode = mode if mode in SUMMARY_MODES else "short"
    selected = filter_chunks_for_summary(
        chunks,
        mode=norm_mode,
        topic=topic,
        section_query=section_query,
        page_start=page_start,
        page_end=page_end,
        vector_scores=vector_scores,
    )
    if not selected:
        raise ValueError("No matching document content found for the selected summary scope.")

    instruction = _MODE_INSTRUCTIONS[norm_mode]
    if norm_mode == "topic" and topic.strip():
        instruction = f"Topic: {topic.strip()}\n{instruction}"
    elif norm_mode == "section" and (section_query.strip() or page_start or page_end):
        scope_parts = []
        if section_query.strip():
            scope_parts.append(f"Section: {section_query.strip()}")
        if page_start or page_end:
            scope_parts.append(f"Pages: {page_start or 1}-{page_end or 'end'}")
        instruction = f"{' | '.join(scope_parts)}\n{instruction}"

    # Special handling for multi-document comparison: summarize each document independently first
    doc_groups: dict[str, list[dict[str, Any]]] = {}
    for ch in selected:
        doc_groups.setdefault(str(ch["document_id"]), []).append(ch)

    if norm_mode == "compare" and len(doc_groups) >= 2:
        per_doc_notes: list[str] = []
        doc_list = list(doc_groups.values())
        for idx, d_chunks in enumerate(doc_list, start=1):
            fname = d_chunks[0].get("filename", f"Document {idx}")
            if on_progress:
                on_progress({"stage": "map_doc", "step": idx, "total": len(doc_list), "filename": fname})
            doc_summary = summarize_documents(
                d_chunks,
                llm_call,
                mode="key_points",
                on_progress=None,
            )["summary"]
            per_doc_notes.append(f"### Document: {fname}\n{doc_summary}")

        final_cmp = _reduce_texts(
            per_doc_notes,
            llm_call,
            instruction,
            max_input_chars=3400,
            max_output_tokens=1200,
            on_progress=on_progress,
        )
        return {
            "mode": norm_mode,
            "summary": final_cmp,
            "chunks_used": len(selected),
            "batches": len(doc_list),
            "strategy": "per_doc_map_reduce",
            "documents": list({c["filename"] for c in selected}),
        }

    batch_limit = 6 if norm_mode in {"short", "key_points"} else 10
    batches = _batch_chunks(selected, max_batch_chars=2500, max_batches=batch_limit)
    max_tokens = 700 if norm_mode == "short" else 1300

    # Fast single-pass path when content fits comfortably inside one prompt
    if len(batches) == 1:
        if on_progress:
            on_progress({"stage": "single_pass", "step": 1, "total": 1})
        context_text = _format_chunk_batch(batches[0])
        messages = [
            {
                "role": "system",
                "content": "You are a precise offline document analyst. Base your answer strictly on the provided excerpts.",
            },
            {
                "role": "user",
                "content": f"{instruction}\n\nDocument Excerpts:\n\n{context_text}",
            },
        ]
        summary_text = llm_call(messages, 0.3, max_tokens).strip()
        return {
            "mode": norm_mode,
            "summary": summary_text,
            "chunks_used": len(selected),
            "batches": 1,
            "strategy": "single_pass",
            "documents": list({c["filename"] for c in selected}),
        }

    # Map phase: extract structured notes per chunk batch
    map_notes: list[str] = []
    for idx, batch in enumerate(batches, start=1):
        if on_progress:
            on_progress({"stage": "map", "step": idx, "total": len(batches)})
        batch_text = _format_chunk_batch(batch)
        focus_hint = f" Focus especially on: {topic}." if norm_mode == "topic" and topic.strip() else ""
        messages = [
            {
                "role": "system",
                "content": "Summarize the following document excerpt concisely in bullet points, preserving key facts, definitions, numbers, and [filename · p.X] citations.",
            },
            {
                "role": "user",
                "content": f"Part {idx} of {len(batches)}.{focus_hint}\n\n{batch_text}",
            },
        ]
        note = llm_call(messages, 0.25, 420).strip()
        if note:
            map_notes.append(note)

    # Reduce phase: combine map notes into the final format
    final_summary = _reduce_texts(
        map_notes,
        llm_call,
        instruction,
        max_input_chars=3400,
        max_output_tokens=max_tokens,
        on_progress=on_progress,
    )
    return {
        "mode": norm_mode,
        "summary": final_summary,
        "chunks_used": len(selected),
        "batches": len(batches),
        "strategy": "map_reduce",
        "documents": list({c["filename"] for c in selected}),
    }
