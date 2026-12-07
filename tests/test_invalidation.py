"""Unit tests for Phase 5 (invalidation.py)."""

import math
from pathlib import Path
import tempfile
import unittest

import chromadb

from invalidation import invalidate_for_parsed_query, invalidate_tables
from payload_store import PayloadStore
from sql_parser import parse_and_normalize_sql
from vector_cache import VectorCache


class _DeterministicEmbedder:
    def encode(self, sentences: str | list[str], normalize_embeddings: bool = True):
        text = sentences if isinstance(sentences, str) else sentences[0]
        vec = [float(len(text)), float(sum(ord(c) for c in text) % 97), 1.0]
        if normalize_embeddings:
            norm = math.sqrt(sum(v * v for v in vec))
            vec = [v / norm for v in vec]
        return vec


class TestInvalidation(unittest.TestCase):
    """Test write/DDL cache invalidation across SQLite PayloadStore and ChromaDB VectorCache."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.store = PayloadStore(db_path=Path(self._tmpdir.name) / "cache.db")
        self.client = chromadb.EphemeralClient()
        self.collection_name = f"inv_test_{self._testMethodName}"
        self.vcache = VectorCache(
            collection_name=self.collection_name,
            model=_DeterministicEmbedder(),
            client=self.client,
        )

        seed = [
            ("c_users", "SELECT id, name FROM users WHERE age > 30", [{"id": 1, "name": "Alice"}]),
            (
                "c_join",
                "SELECT u.name, o.total FROM users u JOIN orders o ON u.id = o.user_id",
                [{"name": "Alice", "total": 50}],
            ),
            ("c_products", "SELECT id, title FROM products", [{"id": 10, "title": "Mouse"}]),
        ]
        for cid, sql, rows in seed:
            parsed = parse_and_normalize_sql(sql)
            self.store.put_payload(cid, parsed.normalized_sql, rows, parsed.tables)
            self.vcache.add_entry(cid, parsed.normalized_sql, {"tables": parsed.tables})

    def tearDown(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._tmpdir.cleanup()

    def test_ignores_read_and_other_queries(self) -> None:
        read_res = invalidate_for_parsed_query(
            parse_and_normalize_sql("SELECT * FROM users"),
            self.store,
            self.vcache,
        )
        self.assertFalse(read_res.triggered)
        self.assertEqual(read_res.invalidated_cache_ids, [])

        other_res = invalidate_for_parsed_query(
            parse_and_normalize_sql("SHOW TABLES"),
            self.store,
            self.vcache,
        )
        self.assertFalse(other_res.triggered)
        self.assertEqual(self.vcache.count(), 3)

    def test_write_invalidates_all_dependent_entries_in_both_stores(self) -> None:
        write_q = parse_and_normalize_sql("UPDATE Users SET age = 31 WHERE id = 1")
        res = invalidate_for_parsed_query(write_q, self.store, self.vcache)

        self.assertTrue(res.triggered)
        self.assertEqual(res.affected_tables, ["users"])
        self.assertEqual(sorted(res.invalidated_cache_ids), ["c_join", "c_users"])
        self.assertEqual(res.sqlite_deleted, 2)
        self.assertEqual(res.vector_deleted, 2)

        # SQLite and ChromaDB stay in sync; products entry stays cached.
        self.assertIsNone(self.store.get_payload("c_users"))
        self.assertIsNone(self.store.get_payload("c_join"))
        self.assertIsNotNone(self.store.get_payload("c_products"))
        self.assertEqual(self.vcache.count(), 1)

    def test_ddl_and_invalidate_tables_helper(self) -> None:
        ddl_q = parse_and_normalize_sql("TRUNCATE TABLE Products")
        ddl_res = invalidate_for_parsed_query(ddl_q, self.store, self.vcache)
        self.assertTrue(ddl_res.triggered)
        self.assertEqual(ddl_res.invalidated_cache_ids, ["c_products"])
        self.assertIsNone(self.store.get_payload("c_products"))
        self.assertEqual(self.vcache.count(), 2)

        # Direct helper with mixed casing and no remaining matches on products
        empty_res = invalidate_tables(["Products", ""], self.store, self.vcache)
        self.assertTrue(empty_res.triggered)
        self.assertEqual(empty_res.affected_tables, ["products"])
        self.assertEqual(empty_res.invalidated_cache_ids, [])

        # Empty table list does nothing
        noop = invalidate_tables([], self.store, self.vcache)
        self.assertFalse(noop.triggered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
