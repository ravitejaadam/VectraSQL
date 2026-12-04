"""Phase 3: Local SentenceTransformer embeddings and persistent ChromaDB vector search."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
from typing import Any, Protocol

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

load_dotenv()


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _sanitize_metadata(
    normalized_sql: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, str | int | float | bool]:
    """Ensure ChromaDB metadata values are scalar primitives and include normalized_sql."""
    clean: dict[str, str | int | float | bool] = {"normalized_sql": normalized_sql}
    if not metadata:
        return clean

    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[str(key)] = value
        elif isinstance(value, (list, tuple, set)):
            clean[str(key)] = ",".join(str(item) for item in value)
        else:
            clean[str(key)] = str(value)
    return clean


class EmbeddingBackend(Protocol):
    """Protocol for embedding backends (SentenceTransformer or test doubles)."""

    def encode(self, sentences: str | list[str], normalize_embeddings: bool = True) -> Any: ...


@dataclass
class VectorMatch:
    """A semantic similarity candidate returned by ChromaDB."""

    cache_id: str
    similarity: float
    normalized_sql: str
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorCache:
    """Manages local query embeddings and cosine-similarity retrieval in ChromaDB."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        embedding_model: str | None = None,
        similarity_threshold: float | None = None,
        collection_name: str = "semquery_cache",
        model: EmbeddingBackend | None = None,
        client: Any | None = None,
    ) -> None:
        self.persist_dir = str(
            persist_dir
            if persist_dir is not None
            else (os.getenv("CHROMA_PERSIST_DIR") or "./chroma_db")
        )
        self.embedding_model_name = (
            embedding_model
            if embedding_model is not None
            else (os.getenv("EMBEDDING_MODEL") or "all-MiniLM-L6-v2")
        )
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else _env_float("SIMILARITY_THRESHOLD", 0.92)
        )
        self.collection_name = collection_name
        self._lock = threading.Lock()

        if model is not None:
            self._model: EmbeddingBackend = model
        else:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.embedding_model_name)

        if client is not None:
            self._client = client
        else:
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=Settings(anonymized_telemetry=False),
            )

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def embed_query(self, text: str) -> list[float]:
        """Compute a normalized embedding vector for the given SQL text."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Cannot embed empty SQL text.")

        vector = self._model.encode(text, normalize_embeddings=True)
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        return [float(x) for x in vector]

    def add_entry(
        self,
        cache_id: str,
        normalized_sql: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Embed normalized_sql and upsert it with metadata into ChromaDB under cache_id."""
        if not cache_id or not cache_id.strip():
            raise ValueError("cache_id must be a non-empty string.")

        embedding = self.embed_query(normalized_sql)
        clean_metadata = _sanitize_metadata(normalized_sql, metadata)

        with self._lock:
            self._collection.upsert(
                ids=[cache_id],
                embeddings=[embedding],
                metadatas=[clean_metadata],
                documents=[normalized_sql],
            )

    def search_similar(
        self,
        normalized_sql: str,
        top_k: int = 5,
        min_similarity: float | None = None,
    ) -> list[VectorMatch]:
        """Return up to top_k cached candidates whose cosine similarity meets threshold."""
        if top_k <= 0:
            return []

        threshold = (
            self.similarity_threshold if min_similarity is None else float(min_similarity)
        )
        query_embedding = self.embed_query(normalized_sql)

        with self._lock:
            total = self._collection.count()
            if total == 0:
                return []

            n_results = min(top_k, total)
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["metadatas", "distances", "documents"],
            )

        ids = (results.get("ids") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]

        matches: list[VectorMatch] = []
        for idx, cache_id in enumerate(ids):
            distance = float(distances[idx]) if idx < len(distances) else 1.0
            similarity = max(0.0, min(1.0, 1.0 - distance))
            if similarity < threshold:
                continue

            meta = dict(metadatas[idx]) if idx < len(metadatas) and metadatas[idx] else {}
            doc = documents[idx] if idx < len(documents) else ""
            cand_sql = str(meta.get("normalized_sql") or doc or "")

            matches.append(
                VectorMatch(
                    cache_id=str(cache_id),
                    similarity=similarity,
                    normalized_sql=cand_sql,
                    metadata=meta,
                )
            )

        matches.sort(key=lambda m: m.similarity, reverse=True)
        return matches

    def delete_entries(self, cache_ids: list[str]) -> int:
        """Delete specified cache_ids from ChromaDB; returns number of IDs requested."""
        unique_ids = list(dict.fromkeys(cid for cid in cache_ids if cid))
        if not unique_ids:
            return 0

        with self._lock:
            self._collection.delete(ids=unique_ids)
        return len(unique_ids)

    def clear(self) -> int:
        """Remove all vector entries from the ChromaDB collection."""
        with self._lock:
            existing = self._collection.get(include=[])
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)

    def count(self) -> int:
        """Return total number of vectors currently stored in the collection."""
        with self._lock:
            return int(self._collection.count())

    def get_stats(self) -> dict[str, Any]:
        """Return vector store status and configuration."""
        return {
            "vector_count": self.count(),
            "embedding_model": self.embedding_model_name,
            "similarity_threshold": self.similarity_threshold,
            "persist_dir": self.persist_dir,
            "collection_name": self.collection_name,
        }


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        cache = VectorCache(persist_dir=tmpdir, similarity_threshold=0.80)
        cache.add_entry(
            "c1",
            "SELECT id, name, age FROM users WHERE age > 30",
            {"tables": ["users"]},
        )
        cache.add_entry(
            "c2",
            "SELECT id, total FROM orders WHERE status = 'paid'",
            {"tables": ["orders"]},
        )

        # Exact normalized SQL should match with similarity ~ 1.0
        exact_hits = cache.search_similar("SELECT id, name, age FROM users WHERE age > 30")
        assert exact_hits and exact_hits[0].cache_id == "c1"
        assert exact_hits[0].similarity > 0.99

        # Semantically close SQL should surface c1
        similar_hits = cache.search_similar(
            "SELECT u.id, u.name, u.age FROM users AS u WHERE u.age > 30",
            min_similarity=0.85,
        )
        print("Similar hits:", [(h.cache_id, round(h.similarity, 4)) for h in similar_hits])
        assert similar_hits and similar_hits[0].cache_id == "c1"

        # Deletion removes entry from search
        cache.delete_entries(["c1"])
        assert cache.count() == 1
        assert cache.search_similar("SELECT id, name, age FROM users WHERE age > 30") == []
        print("Phase 3 self-tests passed:", cache.get_stats())
