from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalStorage:
    """Thread-safe SQLite storage for conversations, documents, and telemetry."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    system_prompt TEXT,
                    temperature REAL,
                    max_tokens INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT,
                    metrics_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv_created
                    ON messages(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT,
                    filename TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    ocr_pages INTEGER NOT NULL DEFAULT 0,
                    text_pages INTEGER NOT NULL DEFAULT 0,
                    extraction_method TEXT NOT NULL DEFAULT 'pypdf',
                    status TEXT NOT NULL DEFAULT 'ready',
                    error TEXT,
                    file_hash TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    conversation_id TEXT,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'text',
                    content_hash TEXT,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_conv
                    ON document_chunks(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_doc
                    ON document_chunks(document_id);

                CREATE TABLE IF NOT EXISTS chunk_embeddings (
                    chunk_id INTEGER PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (chunk_id) REFERENCES document_chunks(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunk_emb_hash
                    ON chunk_embeddings(content_hash);

                CREATE TABLE IF NOT EXISTS conversation_memories (
                    conversation_id TEXT PRIMARY KEY,
                    summary_text TEXT NOT NULL,
                    covered_message_count INTEGER NOT NULL DEFAULT 0,
                    last_message_id TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS telemetry_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT,
                    kind TEXT NOT NULL,
                    model TEXT,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    ttft_ms REAL,
                    total_ms REAL NOT NULL,
                    tokens_per_sec REAL,
                    prompt_per_sec REAL,
                    status TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_telemetry_created
                    ON telemetry_runs(created_at DESC);

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            # Additive column migrations for existing databases (never overwrite existing data)
            self._ensure_column(conn, "documents", "ocr_pages", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "documents", "text_pages", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "documents", "extraction_method", "TEXT NOT NULL DEFAULT 'pypdf'")
            self._ensure_column(conn, "documents", "status", "TEXT NOT NULL DEFAULT 'ready'")
            self._ensure_column(conn, "documents", "error", "TEXT")
            self._ensure_column(conn, "documents", "file_hash", "TEXT")
            self._ensure_column(conn, "document_chunks", "source_type", "TEXT NOT NULL DEFAULT 'text'")
            self._ensure_column(conn, "document_chunks", "content_hash", "TEXT")

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    # ---- Conversations ----

    def list_conversations(self, query: str = "") -> list[dict[str, Any]]:
        q = (query or "").strip().lower()
        with self._connect() as conn:
            if q:
                like = f"%{q}%"
                rows = conn.execute(
                    """
                    SELECT DISTINCT c.*,
                        (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count,
                        (SELECT COUNT(*) FROM documents d WHERE d.conversation_id = c.id) AS document_count
                    FROM conversations c
                    LEFT JOIN messages m ON m.conversation_id = c.id
                    WHERE LOWER(c.title) LIKE ? OR LOWER(COALESCE(m.content, '')) LIKE ?
                    ORDER BY c.pinned DESC, c.updated_at DESC
                    """,
                    (like, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.*,
                        (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count,
                        (SELECT COUNT(*) FROM documents d WHERE d.conversation_id = c.id) AS document_count
                    FROM conversations c
                    ORDER BY c.pinned DESC, c.updated_at DESC
                    """
                ).fetchall()
        return [self._row_to_conversation(r) for r in rows]

    def create_conversation(
        self,
        title: str = "New Chat",
        conv_id: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        pinned: bool = False,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        cid = conv_id or str(uuid.uuid4())
        now = utc_now_iso()
        c_at = created_at or now
        u_at = updated_at or c_at
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, pinned, system_prompt, temperature, max_tokens, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    (title or "New Chat").strip()[:120] or "New Chat",
                    1 if pinned else 0,
                    system_prompt,
                    temperature,
                    max_tokens,
                    c_at,
                    u_at,
                ),
            )
        return self.get_conversation(cid, include_details=False)  # type: ignore[return-value]

    def get_conversation(
        self, conv_id: str, include_details: bool = True
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.*,
                    (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count,
                    (SELECT COUNT(*) FROM documents d WHERE d.conversation_id = c.id) AS document_count
                FROM conversations c
                WHERE c.id = ?
                """,
                (conv_id,),
            ).fetchone()
            if not row:
                return None
            conv = self._row_to_conversation(row)
            if include_details:
                msg_rows = conn.execute(
                    "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
                    (conv_id,),
                ).fetchall()
                doc_rows = conn.execute(
                    "SELECT * FROM documents WHERE conversation_id = ? ORDER BY created_at DESC",
                    (conv_id,),
                ).fetchall()
                conv["messages"] = [self._row_to_message(m) for m in msg_rows]
                conv["documents"] = [dict(d) for d in doc_rows]
        return conv

    def update_conversation(
        self,
        conv_id: str,
        title: str | None = None,
        pinned: bool | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        touch: bool = False,
    ) -> dict[str, Any] | None:
        existing = self.get_conversation(conv_id, include_details=False)
        if not existing:
            return None
        fields: list[str] = []
        params: list[Any] = []
        if title is not None:
            cleaned = title.strip()[:120] or "New Chat"
            fields.append("title = ?")
            params.append(cleaned)
        if pinned is not None:
            fields.append("pinned = ?")
            params.append(1 if pinned else 0)
        if system_prompt is not None:
            fields.append("system_prompt = ?")
            params.append(system_prompt)
        if temperature is not None:
            fields.append("temperature = ?")
            params.append(temperature)
        if max_tokens is not None:
            fields.append("max_tokens = ?")
            params.append(max_tokens)
        if touch or fields:
            fields.append("updated_at = ?")
            params.append(utc_now_iso())

        if fields:
            params.append(conv_id)
            with self._connect() as conn:
                conn.execute(
                    f"UPDATE conversations SET {', '.join(fields)} WHERE id = ?",
                    params,
                )
        return self.get_conversation(conv_id, include_details=False)

    def delete_conversation(self, conv_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            return cur.rowcount > 0

    def clear_conversation_messages(self, conv_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
            conn.execute("DELETE FROM conversation_memories WHERE conversation_id = ?", (conv_id,))
            conn.execute(
                "UPDATE conversations SET title = 'New Chat', updated_at = ? WHERE id = ?",
                (utc_now_iso(), conv_id),
            )
            return cur.rowcount >= 0

    def delete_all_conversations(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM conversations")

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        metrics: dict[str, Any] | None = None,
        created_at: str | None = None,
        auto_title: bool = True,
    ) -> dict[str, Any]:
        msg_id = str(uuid.uuid4())
        now = created_at or utc_now_iso()
        sources_json = json.dumps(sources) if sources else None
        metrics_json = json.dumps(metrics) if metrics else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, sources_json, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, conv_id, role, content, sources_json, metrics_json, now),
            )
            if auto_title and role == "user":
                row = conn.execute(
                    "SELECT title, (SELECT COUNT(*) FROM messages WHERE conversation_id = ?) AS cnt FROM conversations WHERE id = ?",
                    (conv_id, conv_id),
                ).fetchone()
                if row and (row["title"] == "New Chat" or row["cnt"] <= 1):
                    cleaned = " ".join(content.split())
                    derived = (cleaned[:44] + "...") if len(cleaned) > 44 else (cleaned or "New Chat")
                    conn.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                        (derived, now, conv_id),
                    )
                else:
                    conn.execute(
                        "UPDATE conversations SET updated_at = ? WHERE id = ?",
                        (now, conv_id),
                    )
            else:
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conv_id),
                )

        return {
            "id": msg_id,
            "conversation_id": conv_id,
            "role": role,
            "content": content,
            "sources": sources or [],
            "metrics": metrics,
            "timestamp": now,
        }

    def import_legacy_conversations(self, chats: list[dict[str, Any]]) -> int:
        """Import chats from client localStorage if they don't already exist."""
        imported = 0
        for chat in chats:
            if not isinstance(chat, dict):
                continue
            cid = str(chat.get("id") or "").strip() or str(uuid.uuid4())
            if self.get_conversation(cid, include_details=False):
                continue
            msgs = chat.get("messages")
            if not isinstance(msgs, list):
                continue
            # Skip empty placeholder chats if we already have conversations
            if not msgs and self.list_conversations():
                continue
            self.create_conversation(
                title=str(chat.get("title") or "Imported Chat"),
                conv_id=cid,
                created_at=chat.get("createdAt") or utc_now_iso(),
                updated_at=chat.get("updatedAt") or utc_now_iso(),
            )
            for msg in msgs:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role") or "").lower()
                content = msg.get("content")
                if role in {"user", "assistant", "system"} and isinstance(content, str) and content.strip():
                    self.add_message(
                        cid,
                        role,
                        content,
                        created_at=msg.get("timestamp") or utc_now_iso(),
                        auto_title=False,
                    )
            imported += 1
        return imported

    # ---- Documents & Chunks ----

    def create_document_placeholder(
        self,
        doc_id: str,
        conversation_id: str | None,
        filename: str,
        file_size: int,
        file_hash: str | None = None,
        status: str = "processing",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, conversation_id, filename, file_size, page_count, chunk_count,
                    char_count, ocr_pages, text_pages, extraction_method, status, error, file_hash, created_at
                )
                VALUES (?, ?, ?, ?, 0, 0, 0, 0, 0, 'pending', ?, NULL, ?, ?)
                """,
                (doc_id, conversation_id, filename, file_size, status, file_hash, now),
            )
        return self.get_document(doc_id)  # type: ignore[return-value]

    def complete_document_indexing(
        self,
        doc_id: str,
        conversation_id: str | None,
        page_count: int,
        chunks: list[dict[str, Any]],
        char_count: int,
        ocr_pages: int = 0,
        text_pages: int = 0,
        extraction_method: str = "pypdf",
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            existing = conn.execute("SELECT id FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if not existing:
                return None
            conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))
            conn.execute(
                """
                UPDATE documents
                SET page_count = ?, chunk_count = ?, char_count = ?,
                    ocr_pages = ?, text_pages = ?, extraction_method = ?,
                    status = 'ready', error = NULL
                WHERE id = ?
                """,
                (page_count, len(chunks), char_count, ocr_pages, text_pages, extraction_method, doc_id),
            )
            inserted_ids: list[int] = []
            for ch in chunks:
                cur = conn.execute(
                    """
                    INSERT INTO document_chunks (
                        document_id, conversation_id, page_number, chunk_index,
                        content, token_count, source_type, content_hash
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        conversation_id,
                        int(ch["page_number"]),
                        int(ch["chunk_index"]),
                        ch["content"],
                        int(ch["token_count"]),
                        ch.get("source_type", "text"),
                        ch.get("content_hash"),
                    ),
                )
                if cur.lastrowid is not None:
                    inserted_ids.append(int(cur.lastrowid))
        doc = self.get_document(doc_id)
        if doc is not None:
            doc["inserted_chunk_ids"] = inserted_ids
        return doc

    def fail_document_indexing(self, doc_id: str, error_message: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET status = 'error', error = ? WHERE id = ?",
                (error_message[:500], doc_id),
            )

    def save_document(
        self,
        doc_id: str,
        conversation_id: str | None,
        filename: str,
        file_size: int,
        page_count: int,
        chunks: list[dict[str, Any]],
        char_count: int,
        ocr_pages: int = 0,
        text_pages: int = 0,
        extraction_method: str = "pypdf",
        file_hash: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, conversation_id, filename, file_size, page_count, chunk_count,
                    char_count, ocr_pages, text_pages, extraction_method, status, error, file_hash, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ready', NULL, ?, ?)
                """,
                (
                    doc_id,
                    conversation_id,
                    filename,
                    file_size,
                    page_count,
                    len(chunks),
                    char_count,
                    ocr_pages,
                    text_pages,
                    extraction_method,
                    file_hash,
                    now,
                ),
            )
            inserted_ids: list[int] = []
            for ch in chunks:
                cur = conn.execute(
                    """
                    INSERT INTO document_chunks (
                        document_id, conversation_id, page_number, chunk_index,
                        content, token_count, source_type, content_hash
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        conversation_id,
                        int(ch["page_number"]),
                        int(ch["chunk_index"]),
                        ch["content"],
                        int(ch["token_count"]),
                        ch.get("source_type", "text"),
                        ch.get("content_hash"),
                    ),
                )
                if cur.lastrowid is not None:
                    inserted_ids.append(int(cur.lastrowid))
        return {
            "id": doc_id,
            "conversation_id": conversation_id,
            "filename": filename,
            "file_size": file_size,
            "page_count": page_count,
            "chunk_count": len(chunks),
            "char_count": char_count,
            "ocr_pages": ocr_pages,
            "text_pages": text_pages,
            "extraction_method": extraction_method,
            "status": "ready",
            "error": None,
            "file_hash": file_hash,
            "created_at": now,
            "inserted_chunk_ids": inserted_ids,
        }

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def list_documents(
        self, conversation_id: str | None = None, include_all: bool = False
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if include_all or not conversation_id:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY created_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE conversation_id = ? OR conversation_id IS NULL ORDER BY created_at DESC",
                    (conversation_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_document_chunk_ids(self, doc_id: str) -> list[int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM document_chunks WHERE document_id = ? ORDER BY id ASC",
                (doc_id,),
            ).fetchall()
        return [int(r["id"]) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    def get_chunks_for_search(
        self,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if document_ids:
                placeholders = ",".join("?" for _ in document_ids)
                rows = conn.execute(
                    f"""
                    SELECT dc.id, dc.document_id, dc.conversation_id, dc.page_number,
                           dc.chunk_index, dc.content, dc.token_count, dc.source_type,
                           dc.content_hash, d.filename
                    FROM document_chunks dc
                    JOIN documents d ON d.id = dc.document_id
                    WHERE dc.document_id IN ({placeholders}) AND d.status = 'ready'
                    ORDER BY dc.page_number ASC, dc.chunk_index ASC
                    """,
                    list(document_ids),
                ).fetchall()
            elif conversation_id:
                rows = conn.execute(
                    """
                    SELECT dc.id, dc.document_id, dc.conversation_id, dc.page_number,
                           dc.chunk_index, dc.content, dc.token_count, dc.source_type,
                           dc.content_hash, d.filename
                    FROM document_chunks dc
                    JOIN documents d ON d.id = dc.document_id
                    WHERE (dc.conversation_id = ? OR dc.conversation_id IS NULL) AND d.status = 'ready'
                    ORDER BY dc.id ASC
                    """,
                    (conversation_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT dc.id, dc.document_id, dc.conversation_id, dc.page_number,
                           dc.chunk_index, dc.content, dc.token_count, dc.source_type,
                           dc.content_hash, d.filename
                    FROM document_chunks dc
                    JOIN documents d ON d.id = dc.document_id
                    WHERE d.status = 'ready'
                    ORDER BY dc.id ASC
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    def get_chunks_by_ids(self, chunk_ids: list[int]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT dc.id, dc.document_id, dc.conversation_id, dc.page_number,
                       dc.chunk_index, dc.content, dc.token_count, dc.source_type,
                       dc.content_hash, d.filename
                FROM document_chunks dc
                JOIN documents d ON d.id = dc.document_id
                WHERE dc.id IN ({placeholders}) AND d.status = 'ready'
                """,
                [int(cid) for cid in chunk_ids],
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Vector Embedding Cache ----

    def get_cached_embeddings_by_hashes(
        self, content_hashes: list[str], model_name: str
    ) -> dict[str, bytes]:
        clean = [h for h in set(content_hashes) if h]
        if not clean:
            return {}
        placeholders = ",".join("?" for _ in clean)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT content_hash, embedding_blob
                FROM chunk_embeddings
                WHERE model_name = ? AND content_hash IN ({placeholders})
                GROUP BY content_hash
                """,
                [model_name, *clean],
            ).fetchall()
        return {str(r["content_hash"]): bytes(r["embedding_blob"]) for r in rows}

    def save_chunk_embeddings(
        self,
        entries: list[tuple[int, str, int, str, bytes]],
    ) -> None:
        if not entries:
            return
        now = utc_now_iso()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunk_embeddings (
                    chunk_id, content_hash, embedding_dim, model_name, embedding_blob, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [(cid, chash, dim, mname, blob, now) for cid, chash, dim, mname, blob in entries],
            )

    def get_all_chunk_embeddings(self, model_name: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if model_name:
                rows = conn.execute(
                    """
                    SELECT ce.chunk_id, ce.embedding_dim, ce.model_name, ce.embedding_blob
                    FROM chunk_embeddings ce
                    JOIN document_chunks dc ON dc.id = ce.chunk_id
                    JOIN documents d ON d.id = dc.document_id
                    WHERE ce.model_name = ? AND d.status = 'ready'
                    ORDER BY ce.chunk_id ASC
                    """,
                    (model_name,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ce.chunk_id, ce.embedding_dim, ce.model_name, ce.embedding_blob
                    FROM chunk_embeddings ce
                    JOIN document_chunks dc ON dc.id = ce.chunk_id
                    JOIN documents d ON d.id = dc.document_id
                    WHERE d.status = 'ready'
                    ORDER BY ce.chunk_id ASC
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    # ---- Conversation Memory ----

    def get_conversation_memory(self, conv_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversation_memories WHERE conversation_id = ?",
                (conv_id,),
            ).fetchone()
        return dict(row) if row else None

    def upsert_conversation_memory(
        self,
        conv_id: str,
        summary_text: str,
        covered_message_count: int,
        last_message_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_memories (
                    conversation_id, summary_text, covered_message_count, last_message_id, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    summary_text = excluded.summary_text,
                    covered_message_count = excluded.covered_message_count,
                    last_message_id = excluded.last_message_id,
                    updated_at = excluded.updated_at
                """,
                (conv_id, summary_text, covered_message_count, last_message_id, now),
            )
        return self.get_conversation_memory(conv_id)  # type: ignore[return-value]

    def clear_conversation_memory(self, conv_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversation_memories WHERE conversation_id = ?",
                (conv_id,),
            )
            return cur.rowcount > 0

    def list_memories(self, exclude_conv_id: str | None = None, limit: int = 15) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if exclude_conv_id:
                rows = conn.execute(
                    """
                    SELECT cm.*, c.title
                    FROM conversation_memories cm
                    JOIN conversations c ON c.id = cm.conversation_id
                    WHERE cm.conversation_id != ?
                    ORDER BY cm.updated_at DESC
                    LIMIT ?
                    """,
                    (exclude_conv_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT cm.*, c.title
                    FROM conversation_memories cm
                    JOIN conversations c ON c.id = cm.conversation_id
                    ORDER BY cm.updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_document_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM documents) AS document_count,
                    (SELECT COUNT(*) FROM document_chunks) AS chunk_count,
                    (SELECT COALESCE(SUM(file_size), 0) FROM documents) AS total_bytes,
                    (SELECT COALESCE(SUM(page_count), 0) FROM documents) AS total_pages
                """
            ).fetchone()
        return dict(row) if row else {"document_count": 0, "chunk_count": 0, "total_bytes": 0, "total_pages": 0}

    # ---- Telemetry ----

    def record_telemetry(
        self,
        *,
        kind: str,
        total_ms: float,
        status: str = "ok",
        conversation_id: str | None = None,
        model: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        ttft_ms: float | None = None,
        tokens_per_sec: float | None = None,
        prompt_per_sec: float | None = None,
        error: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_runs (
                    conversation_id, kind, model, prompt_tokens, completion_tokens,
                    total_tokens, ttft_ms, total_ms, tokens_per_sec, prompt_per_sec,
                    status, error, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    kind,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    ttft_ms,
                    round(total_ms, 2),
                    round(tokens_per_sec, 2) if tokens_per_sec is not None else None,
                    round(prompt_per_sec, 2) if prompt_per_sec is not None else None,
                    status,
                    error,
                    utc_now_iso(),
                ),
            )

    def get_telemetry_summary(self, limit: int = 30) -> dict[str, Any]:
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    SUM(CASE WHEN kind IN ('chat', 'chat_stream') AND status = 'ok' THEN 1 ELSE 0 END) AS llm_runs,
                    SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS error_runs,
                    COALESCE(SUM(prompt_tokens), 0) AS sum_prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS sum_completion_tokens,
                    AVG(CASE WHEN kind IN ('chat', 'chat_stream') AND status = 'ok' THEN tokens_per_sec END) AS avg_tps,
                    MAX(CASE WHEN kind IN ('chat', 'chat_stream') AND status = 'ok' THEN tokens_per_sec END) AS max_tps,
                    AVG(CASE WHEN kind IN ('chat', 'chat_stream') AND status = 'ok' THEN ttft_ms END) AS avg_ttft_ms,
                    AVG(CASE WHEN kind IN ('chat', 'chat_stream') AND status = 'ok' THEN total_ms END) AS avg_total_ms,
                    AVG(CASE WHEN kind = 'stt' AND status = 'ok' THEN total_ms END) AS avg_stt_ms,
                    AVG(CASE WHEN kind = 'tts' AND status = 'ok' THEN total_ms END) AS avg_tts_ms
                FROM telemetry_runs
                """
            ).fetchone()
            recent = conn.execute(
                """
                SELECT * FROM telemetry_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            counts = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM conversations) AS conversation_count,
                    (SELECT COUNT(*) FROM messages) AS message_count
                """
            ).fetchone()

        return {
            "summary": {
                "total_runs": agg["total_runs"] or 0,
                "llm_runs": agg["llm_runs"] or 0,
                "error_runs": agg["error_runs"] or 0,
                "sum_prompt_tokens": agg["sum_prompt_tokens"] or 0,
                "sum_completion_tokens": agg["sum_completion_tokens"] or 0,
                "avg_tokens_per_sec": round(agg["avg_tps"], 2) if agg["avg_tps"] else 0.0,
                "peak_tokens_per_sec": round(agg["max_tps"], 2) if agg["max_tps"] else 0.0,
                "avg_ttft_ms": round(agg["avg_ttft_ms"], 1) if agg["avg_ttft_ms"] else 0.0,
                "avg_total_ms": round(agg["avg_total_ms"], 1) if agg["avg_total_ms"] else 0.0,
                "avg_stt_ms": round(agg["avg_stt_ms"], 1) if agg["avg_stt_ms"] else 0.0,
                "avg_tts_ms": round(agg["avg_tts_ms"], 1) if agg["avg_tts_ms"] else 0.0,
                "conversation_count": counts["conversation_count"] or 0,
                "message_count": counts["message_count"] or 0,
            },
            "recent_runs": [dict(r) for r in reversed(recent)],
        }

    def clear_telemetry(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM telemetry_runs")

    # ---- Helpers ----

    @staticmethod
    def _row_to_conversation(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "pinned": bool(row["pinned"]),
            "system_prompt": row["system_prompt"],
            "temperature": row["temperature"],
            "max_tokens": row["max_tokens"],
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
            "message_count": row["message_count"] if "message_count" in row.keys() else 0,
            "document_count": row["document_count"] if "document_count" in row.keys() else 0,
        }

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
        sources = []
        metrics = None
        if row["sources_json"]:
            try:
                sources = json.loads(row["sources_json"])
            except ValueError:
                sources = []
        if row["metrics_json"]:
            try:
                metrics = json.loads(row["metrics_json"])
            except ValueError:
                metrics = None
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "sources": sources,
            "metrics": metrics,
            "timestamp": row["created_at"],
        }
