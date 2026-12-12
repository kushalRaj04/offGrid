from __future__ import annotations

from collections import OrderedDict
import os
import threading
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import faiss
import numpy as np
import torch

from services.storage import LocalStorage


class LocalVectorStore:
    """Thread-safe local Sentence-Transformers + persistent FAISS IndexIDMap2 store."""

    def __init__(
        self,
        model_dir: Path,
        index_path: Path,
    ):
        self.model_dir = Path(model_dir)
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_name = self.model_dir.name or "bge-small-en-v1.5"

        self._model_lock = threading.Lock()
        self._index_lock = threading.RLock()
        self._cache_lock = threading.Lock()
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._model: Any = None
        self._index: faiss.IndexIDMap2 | None = None
        self._dim: int | None = None

    def is_model_available(self) -> bool:
        return (self.model_dir / "config.json").is_file()

    def get_status(self) -> dict[str, Any]:
        with self._index_lock:
            ntotal = int(self._index.ntotal) if self._index is not None else 0
            if self._index is None and self.index_path.is_file():
                try:
                    self._load_or_init_index()
                    ntotal = int(self._index.ntotal) if self._index is not None else 0
                except Exception:
                    ntotal = 0
        return {
            "available": self.is_model_available(),
            "loaded": self._model is not None,
            "model": self.model_name if self.is_model_available() else None,
            "model_dir": str(self.model_dir),
            "index_path": str(self.index_path),
            "indexed_vectors": ntotal,
            "dimension": self._dim,
            "engine": "sentence-transformers + FAISS (CPU offline)",
        }

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                if not self.is_model_available():
                    raise FileNotFoundError(
                        f"Local embedding model not found at {self.model_dir}."
                    )
                from sentence_transformers import SentenceTransformer

                # Bound PyTorch CPU threads so embedding inference doesn't starve llama-server
                try:
                    cpu_n = os.cpu_count() or 2
                    torch.set_num_threads(max(1, min(2, cpu_n)))
                except Exception:
                    pass

                self._model = SentenceTransformer(
                    str(self.model_dir),
                    device="cpu",
                    local_files_only=True,
                )
                dim_fn = getattr(
                    self._model,
                    "get_embedding_dimension",
                    getattr(self._model, "get_sentence_embedding_dimension", None),
                )
                self._dim = int(dim_fn()) if callable(dim_fn) else 384
        return self._model

    def _load_or_init_index(self, dim: int | None = None) -> faiss.IndexIDMap2:
        with self._index_lock:
            if self._index is not None:
                return self._index

            if self.index_path.is_file():
                loaded = faiss.read_index(str(self.index_path))
                if not isinstance(loaded, faiss.IndexIDMap2):
                    loaded = faiss.IndexIDMap2(loaded)
                self._index = loaded
                self._dim = int(loaded.d)
                return self._index

            target_dim = dim or self._dim or 384
            base = faiss.IndexFlatIP(target_dim)
            self._index = faiss.IndexIDMap2(base)
            self._dim = target_dim
            return self._index

    def _save_index_atomic(self) -> None:
        with self._index_lock:
            if self._index is None:
                return
            tmp_path = self.index_path.with_suffix(".index.tmp")
            faiss.write_index(self._index, str(tmp_path))
            os.replace(tmp_path, self.index_path)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim or 384), dtype=np.float32)
        if len(texts) == 1:
            key = texts[0]
            with self._cache_lock:
                cached = self._query_cache.get(key)
                if cached is not None:
                    self._query_cache.move_to_end(key)
                    return cached.copy()

        model = self._get_model()
        with torch.inference_mode():
            vecs = model.encode(
                texts,
                batch_size=16,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        arr = np.asarray(vecs, dtype=np.float32)

        if len(texts) == 1:
            key = texts[0]
            with self._cache_lock:
                self._query_cache[key] = arr.copy()
                while len(self._query_cache) > 64:
                    self._query_cache.popitem(last=False)
        return arr

    def sync_from_storage(self, storage: LocalStorage) -> int:
        """Ensure FAISS index reflects all cached SQLite embeddings on startup or recovery."""
        rows = storage.get_all_chunk_embeddings(model_name=self.model_name)
        with self._index_lock:
            if not rows:
                dim = self._dim or 384
                self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
                self._dim = dim
                self._save_index_atomic()
                return 0

            dim = int(rows[0]["embedding_dim"])
            base = faiss.IndexFlatIP(dim)
            index = faiss.IndexIDMap2(base)
            ids = np.array([int(r["chunk_id"]) for r in rows], dtype=np.int64)
            vecs = np.vstack(
                [np.frombuffer(r["embedding_blob"], dtype=np.float32) for r in rows]
            ).astype(np.float32)
            index.add_with_ids(vecs, ids)
            self._index = index
            self._dim = dim
            self._save_index_atomic()
            return len(rows)

    def index_chunks(self, chunks: list[dict[str, Any]], storage: LocalStorage) -> dict[str, int]:
        """Generate and store embeddings for chunks, skipping duplicate content hashes."""
        if not chunks:
            return {"total": 0, "encoded": 0, "reused": 0}

        hashes = [str(ch.get("content_hash") or "") for ch in chunks]
        cached_by_hash = storage.get_cached_embeddings_by_hashes(hashes, self.model_name)

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        vectors: list[np.ndarray | None] = [None] * len(chunks)
        reused_count = 0

        for idx, ch in enumerate(chunks):
            chash = str(ch.get("content_hash") or "")
            if chash and chash in cached_by_hash:
                vec = np.frombuffer(cached_by_hash[chash], dtype=np.float32).copy()
                vectors[idx] = vec
                reused_count += 1
            else:
                missing_indices.append(idx)
                missing_texts.append(ch["content"])

        encoded_count = len(missing_texts)
        if missing_texts:
            new_vecs = self.encode_texts(missing_texts)
            for pos, vec in zip(missing_indices, new_vecs):
                vectors[pos] = vec

        valid_pairs = [
            (chunks[idx], vectors[idx])
            for idx in range(len(chunks))
            if vectors[idx] is not None and chunks[idx].get("id") is not None
        ]
        if not valid_pairs:
            return {"total": len(chunks), "encoded": encoded_count, "reused": reused_count}

        dim = int(valid_pairs[0][1].shape[0])  # type: ignore[union-attr]
        sqlite_rows: list[tuple[int, str, int, str, bytes]] = []
        faiss_ids: list[int] = []
        faiss_vecs: list[np.ndarray] = []

        for ch, vec in valid_pairs:
            cid = int(ch["id"])
            chash = str(ch.get("content_hash") or "")
            arr = np.asarray(vec, dtype=np.float32)
            sqlite_rows.append((cid, chash, dim, self.model_name, arr.tobytes()))
            faiss_ids.append(cid)
            faiss_vecs.append(arr)

        storage.save_chunk_embeddings(sqlite_rows)

        with self._index_lock:
            index = self._load_or_init_index(dim=dim)
            if index.d != dim:
                self.sync_from_storage(storage)
                index = self._load_or_init_index(dim=dim)
            id_arr = np.array(faiss_ids, dtype=np.int64)
            vec_mat = np.vstack(faiss_vecs).astype(np.float32)
            # Remove any existing vectors for these IDs before adding to remain idempotent
            try:
                index.remove_ids(id_arr)
            except Exception:
                pass
            index.add_with_ids(vec_mat, id_arr)
            self._save_index_atomic()

        return {"total": len(chunks), "encoded": encoded_count, "reused": reused_count}

    def remove_chunk_ids(self, chunk_ids: list[int]) -> int:
        if not chunk_ids:
            return 0
        with self._index_lock:
            if self._index is None and not self.index_path.is_file():
                return 0
            index = self._load_or_init_index()
            if index.ntotal == 0:
                return 0
            id_arr = np.array([int(cid) for cid in chunk_ids], dtype=np.int64)
            removed = int(index.remove_ids(id_arr))
            self._save_index_atomic()
            return removed

    def search(
        self,
        query: str,
        allowed_chunk_ids: set[int] | None = None,
        top_k: int = 12,
    ) -> dict[int, float]:
        """Return mapping of chunk_id -> cosine similarity for top matching vectors."""
        q = (query or "").strip()
        if not q or not self.is_model_available():
            return {}

        with self._index_lock:
            if self._index is None and not self.index_path.is_file():
                return {}
            index = self._load_or_init_index()
            if index.ntotal == 0:
                return {}

        q_vec = self.encode_texts([q])

        with self._index_lock:
            index = self._load_or_init_index()
            if index.ntotal == 0 or q_vec.shape[1] != index.d:
                return {}

            if allowed_chunk_ids is not None:
                if not allowed_chunk_ids:
                    return {}
                fetch_k = min(int(index.ntotal), max(top_k * 4, len(allowed_chunk_ids)))
            else:
                fetch_k = min(int(index.ntotal), top_k)

            scores, ids = index.search(q_vec, fetch_k)

        results: dict[int, float] = {}
        for score, cid in zip(scores[0], ids[0]):
            if cid < 0:
                continue
            cid_int = int(cid)
            if allowed_chunk_ids is not None and cid_int not in allowed_chunk_ids:
                continue
            results[cid_int] = float(score)
            if len(results) >= top_k:
                break
        return results
