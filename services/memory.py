from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np

from services.pdf_qa import tokenize
from services.storage import LocalStorage

LLMCallable = Callable[[list[dict[str, str]], float, int], str]

DEFAULT_RECENT_WINDOW = 6
DEFAULT_SUMMARIZE_STEP = 4


def _format_turns_for_memory(messages: list[dict[str, Any]], max_chars: int = 2000) -> str:
    lines: list[str] = []
    used = 0
    for msg in messages:
        role = "User" if msg.get("role") == "user" else "Assistant"
        text = " ".join((msg.get("content") or "").split())
        if len(text) > 360:
            text = text[:357] + "..."
        entry = f"{role}: {text}"
        if used + len(entry) > max_chars and lines:
            break
        lines.append(entry)
        used += len(entry) + 1
    return "\n".join(lines)


def _extractive_fallback_summary(existing_summary: str, new_turns: list[dict[str, Any]]) -> str:
    """Deterministic fallback summary if LLM is unreachable during memory compaction."""
    bullets: list[str] = []
    if existing_summary:
        bullets.append(existing_summary.strip())
    for msg in new_turns:
        role = "User" if msg.get("role") == "user" else "Assistant"
        snippet = " ".join((msg.get("content") or "").split())[:140]
        if snippet:
            bullets.append(f"- {role}: {snippet}")
    combined = "\n".join(bullets)
    return combined[-1200:].strip()


class ConversationMemoryManager:
    """Manages per-conversation rolling summaries and cross-conversation recall in SQLite."""

    def __init__(
        self,
        storage: LocalStorage,
        recent_window: int = DEFAULT_RECENT_WINDOW,
        summarize_step: int = DEFAULT_SUMMARIZE_STEP,
    ):
        self.storage = storage
        self.recent_window = recent_window
        self.summarize_step = summarize_step
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _get_conv_lock(self, conv_id: str) -> threading.Lock:
        with self._guard:
            if conv_id not in self._locks:
                self._locks[conv_id] = threading.Lock()
            return self._locks[conv_id]

    def get_memory(self, conv_id: str) -> dict[str, Any] | None:
        return self.storage.get_conversation_memory(conv_id)

    def clear_memory(self, conv_id: str) -> bool:
        return self.storage.clear_conversation_memory(conv_id)

    def maybe_summarize_conversation(
        self,
        conv_id: str,
        llm_call: LLMCallable | None,
        *,
        force: bool = False,
    ) -> dict[str, Any] | None:
        """Summarize older messages once history grows beyond recent_window."""
        lock = self._get_conv_lock(conv_id)
        if not lock.acquire(blocking=force):
            return None
        try:
            conv = self.storage.get_conversation(conv_id, include_details=True)
            if not conv:
                return None

            messages = [m for m in conv.get("messages", []) if m.get("role") in {"user", "assistant"}]
            if force:
                older_msgs = messages
            else:
                if len(messages) < self.recent_window + self.summarize_step:
                    return None
                older_msgs = messages[: len(messages) - self.recent_window]

            existing = self.storage.get_conversation_memory(conv_id)
            covered = int(existing["covered_message_count"]) if existing else 0
            if not force and (len(older_msgs) - covered) < self.summarize_step:
                return existing

            new_slice = older_msgs[covered:] if not force else older_msgs
            if not new_slice:
                return existing

            existing_text = (existing["summary_text"] if existing and not force else "") or ""
            turns_text = _format_turns_for_memory(new_slice)

            summary_text = ""
            if llm_call is not None:
                try:
                    prompt_parts = []
                    if existing_text:
                        prompt_parts.append(f"Existing memory:\n{existing_text}")
                    prompt_parts.append(f"New conversation turns to fold in:\n{turns_text}")
                    llm_messages = [
                        {
                            "role": "system",
                            "content": (
                                "Condense the conversation history into a concise factual memory (<= 160 words). "
                                "Keep user goals, preferences, decisions, names, constraints, and key answers."
                            ),
                        },
                        {"role": "user", "content": "\n\n".join(prompt_parts)},
                    ]
                    summary_text = llm_call(llm_messages, 0.2, 260).strip()
                except Exception:
                    summary_text = ""

            if not summary_text:
                summary_text = _extractive_fallback_summary(existing_text, new_slice)

            last_id = older_msgs[-1].get("id")
            return self.storage.upsert_conversation_memory(
                conv_id=conv_id,
                summary_text=summary_text,
                covered_message_count=len(older_msgs),
                last_message_id=last_id,
            )
        finally:
            lock.release()

    def retrieve_relevant_memories(
        self,
        query: str,
        *,
        exclude_conv_id: str | None = None,
        vector_store: Any = None,
        top_k: int = 2,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant summarized memories from previous conversations."""
        q = (query or "").strip()
        if not q:
            return []
        candidates = self.storage.list_memories(exclude_conv_id=exclude_conv_id, limit=15)
        if not candidates:
            return []

        q_tokens = set(tokenize(q))
        scored: list[tuple[float, dict[str, Any]]] = []

        vec_sims: list[float] | None = None
        if vector_store is not None and getattr(vector_store, "is_model_available", lambda: False)():
            try:
                texts = [q] + [c["summary_text"] for c in candidates]
                vecs = vector_store.encode_texts(texts)
                if len(vecs) == len(texts):
                    qv = vecs[0]
                    vec_sims = [float(np.dot(qv, vecs[i + 1])) for i in range(len(candidates))]
            except Exception:
                vec_sims = None

        for idx, item in enumerate(candidates):
            m_tokens = set(tokenize(f"{item.get('title', '')} {item.get('summary_text', '')}"))
            kw_overlap = (
                len(q_tokens & m_tokens) / max(1.0, float(len(q_tokens)))
                if q_tokens and m_tokens
                else 0.0
            )
            sem = max(0.0, vec_sims[idx]) if vec_sims is not None else 0.0
            score = (0.45 * kw_overlap + 0.55 * sem) if vec_sims is not None else kw_overlap
            threshold = 0.34 if vec_sims is not None else 0.25
            if score >= threshold:
                scored.append((score, {**item, "score": round(score, 3)}))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def prepare_messages_with_memory(
        self,
        messages: list[dict[str, str]],
        conversation_id: str | None,
        *,
        use_memory: bool = True,
        vector_store: Any = None,
    ) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
        """Compact long chat histories using saved summary memory + recall relevant past context."""
        if not use_memory or not conversation_id:
            return messages, None

        conv_memory = self.get_memory(conversation_id)
        last_user = ""
        for msg in reversed(messages):
            if msg["role"] == "user":
                last_user = msg["content"]
                break

        related = self.retrieve_relevant_memories(
            last_user,
            exclude_conv_id=conversation_id,
            vector_store=vector_store,
            top_k=2,
        )

        # Keep system message[0] intact for KV cache, trim older turns if already summarized
        system_msgs = [m for m in messages if m["role"] == "system"]
        non_system = [m for m in messages if m["role"] != "system"]

        trimmed_non_system = non_system
        if conv_memory and len(non_system) > self.recent_window + 1:
            # Keep the most recent turns + latest user turn; older turns are covered by conv_memory
            trimmed_non_system = non_system[-self.recent_window :]

        memory_blocks: list[str] = []
        if conv_memory and conv_memory.get("summary_text"):
            memory_blocks.append(f"Earlier in this conversation:\n{conv_memory['summary_text']}")
        if related:
            rel_lines = [f"- ({r.get('title', 'Previous Chat')}): {r['summary_text']}" for r in related]
            memory_blocks.append("Relevant context from earlier conversations:\n" + "\n".join(rel_lines))

        if not memory_blocks:
            return messages, None

        memory_msg = {
            "role": "system",
            "content": "\n\n".join(memory_blocks),
        }
        # Place after messages[0] so system prompt prefix remains KV-cached
        result = system_msgs[:1] + [memory_msg] + system_msgs[1:] + trimmed_non_system
        meta = {
            "has_summary": bool(conv_memory and conv_memory.get("summary_text")),
            "covered_messages": conv_memory["covered_message_count"] if conv_memory else 0,
            "related_count": len(related),
        }
        return result, meta
