"""Phase 5: Table-level cache invalidation across SQLite and ChromaDB on write/DDL queries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from payload_store import PayloadStore
from sql_parser import ParsedQuery
from vector_cache import VectorCache


_MUTATING_QUERY_TYPES = {"write", "ddl"}


@dataclass(frozen=True)
class InvalidationResult:
    """Summary of cache entries invalidated for affected tables."""

    affected_tables: list[str]
    invalidated_cache_ids: list[str]
    sqlite_deleted: int = 0
    vector_deleted: int = 0
    triggered: bool = False


def invalidate_tables(
    tables: Iterable[str],
    payload_store: PayloadStore,
    vector_cache: VectorCache,
) -> InvalidationResult:
    """Remove all cached SQLite payloads and ChromaDB vectors depending on the given tables."""
    clean_tables = sorted({t.strip().lower() for t in tables if t and t.strip()})
    if not clean_tables:
        return InvalidationResult(
            affected_tables=[],
            invalidated_cache_ids=[],
            triggered=False,
        )

    cache_ids = payload_store.get_cache_ids_by_tables(clean_tables)
    if not cache_ids:
        return InvalidationResult(
            affected_tables=clean_tables,
            invalidated_cache_ids=[],
            sqlite_deleted=0,
            vector_deleted=0,
            triggered=True,
        )

    sqlite_deleted = payload_store.delete_entries(cache_ids)
    vector_deleted = vector_cache.delete_entries(cache_ids)

    return InvalidationResult(
        affected_tables=clean_tables,
        invalidated_cache_ids=cache_ids,
        sqlite_deleted=sqlite_deleted,
        vector_deleted=vector_deleted,
        triggered=True,
    )


def invalidate_for_parsed_query(
    parsed_query: ParsedQuery,
    payload_store: PayloadStore,
    vector_cache: VectorCache,
) -> InvalidationResult:
    """Invalidate dependent cache entries if parsed_query is a write or DDL statement."""
    if parsed_query.query_type not in _MUTATING_QUERY_TYPES or not parsed_query.tables:
        return InvalidationResult(
            affected_tables=[],
            invalidated_cache_ids=[],
            triggered=False,
        )

    return invalidate_tables(parsed_query.tables, payload_store, vector_cache)


if __name__ == "__main__":
    import math
    from pathlib import Path
    import tempfile
    import chromadb
    from sql_parser import parse_and_normalize_sql

    class _DummyEmbedder:
        def encode(self, sentences: str | list[str], normalize_embeddings: bool = True):
            text = sentences if isinstance(sentences, str) else sentences[0]
            vec = [float(len(text)), float(sum(ord(c) for c in text) % 97), 1.0]
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in vec))
                vec = [v / norm for v in vec]
            return vec

    with tempfile.TemporaryDirectory() as tmpdir:
        store = PayloadStore(db_path=Path(tmpdir) / "cache.db")
        client = chromadb.EphemeralClient()
        vcache = VectorCache(
            collection_name="invalidation_selftest",
            model=_DummyEmbedder(),
            client=client,
        )

        # Seed 3 cached queries: users, users+orders join, and products
        q_users = parse_and_normalize_sql("SELECT id, name FROM users WHERE age > 30")
        q_join = parse_and_normalize_sql(
            "SELECT u.name, o.total FROM users u JOIN orders o ON u.id = o.user_id"
        )
        q_products = parse_and_normalize_sql("SELECT id, title FROM products")

        for cid, pq, rows in [
            ("c_users", q_users, [{"id": 1, "name": "Alice"}]),
            ("c_join", q_join, [{"name": "Alice", "total": 99.5}]),
            ("c_products", q_products, [{"id": 10, "title": "Keyboard"}]),
        ]:
            store.put_payload(cid, pq.normalized_sql, rows, pq.tables)
            vcache.add_entry(cid, pq.normalized_sql, {"tables": pq.tables})

        # Read queries must not trigger invalidation
        read_res = invalidate_for_parsed_query(q_users, store, vcache)
        assert not read_res.triggered and read_res.invalidated_cache_ids == []

        # Write on users invalidates c_users and c_join, leaving c_products untouched
        write_q = parse_and_normalize_sql("UPDATE users SET age = 31 WHERE id = 1")
        inv_res = invalidate_for_parsed_query(write_q, store, vcache)
        assert inv_res.triggered
        assert inv_res.affected_tables == ["users"]
        assert sorted(inv_res.invalidated_cache_ids) == ["c_join", "c_users"]
        assert inv_res.sqlite_deleted == 2
        assert inv_res.vector_deleted == 2
        assert store.get_payload("c_users") is None
        assert store.get_payload("c_join") is None
        assert store.get_payload("c_products") is not None
        assert vcache.count() == 1

        # DDL on products invalidates c_products
        ddl_q = parse_and_normalize_sql("ALTER TABLE products ADD COLUMN sku VARCHAR(32)")
        ddl_res = invalidate_for_parsed_query(ddl_q, store, vcache)
        assert ddl_res.invalidated_cache_ids == ["c_products"]
        assert vcache.count() == 0

        print("Phase 5 self-tests passed!")
