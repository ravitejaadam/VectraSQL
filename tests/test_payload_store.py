"""Unit tests for Phase 2 (payload_store.py)."""

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
import tempfile
import time
import unittest

from payload_store import PayloadStore


class TestPayloadStore(unittest.TestCase):
    """Test SQLite payload caching, caps, TTL, LRU eviction, and table dependencies."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "cache.db"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_put_and_get_with_mysql_types(self) -> None:
        store = PayloadStore(db_path=self.db_path)
        rows = [
            {
                "id": 1,
                "total": Decimal("123.45"),
                "created_at": datetime(2026, 12, 4, 9, 30, 0),
                "birth_date": date(1998, 5, 12),
                "raw": b"ok",
            }
        ]
        res = store.put_payload("id_1", "SELECT * FROM orders", rows, ["Orders", "Users"])
        self.assertTrue(res.stored)
        self.assertEqual(res.row_count, 1)
        self.assertEqual(res.evicted_cache_ids, [])

        loaded = store.get_payload("id_1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded[0]["total"], 123.45)
        self.assertEqual(loaded[0]["created_at"], "2026-12-04T09:30:00")
        self.assertEqual(loaded[0]["birth_date"], "1998-05-12")
        self.assertEqual(loaded[0]["raw"], "ok")

        # Table names normalized to lowercase
        self.assertEqual(store.get_cache_ids_by_table("orders"), ["id_1"])
        self.assertEqual(store.get_cache_ids_by_table("users"), ["id_1"])

    def test_max_rows_and_max_bytes_caps(self) -> None:
        store = PayloadStore(
            db_path=self.db_path,
            max_payload_rows=2,
            max_payload_bytes=120,
        )
        over_rows = store.put_payload("r1", "SELECT * FROM t", [{"a": 1}, {"a": 2}, {"a": 3}], ["t"])
        self.assertFalse(over_rows.stored)
        self.assertIn("MAX_PAYLOAD_ROWS", over_rows.reason or "")

        over_bytes = store.put_payload("b1", "SELECT * FROM t", [{"blob": "x" * 150}], ["t"])
        self.assertFalse(over_bytes.stored)
        self.assertIn("MAX_PAYLOAD_BYTES", over_bytes.reason or "")
        self.assertEqual(store.get_stats()["entry_count"], 0)

    def test_ttl_expiration_and_purge(self) -> None:
        store = PayloadStore(db_path=self.db_path, default_ttl_seconds=1)
        # Insert live entry first, then an immediately-expiring entry so put_payload
        # does not already purge exp_1 before purge_expired() is tested.
        store.put_payload("live_1", "SELECT 2", [{"v": 2}], ["users"], ttl_seconds=60)
        store.put_payload("exp_1", "SELECT 1", [{"v": 1}], ["users"], ttl_seconds=0)
        time.sleep(0.02)

        # purge_expired removes exp_1 but keeps live_1
        purged = store.purge_expired()
        self.assertEqual(purged, ["exp_1"])
        self.assertIsNone(store.get_payload("exp_1"))
        self.assertEqual(store.get_payload("live_1"), [{"v": 2}])
        self.assertEqual(store.get_cache_ids_by_table("users"), ["live_1"])

        # Expired entries are also reclaimed automatically on the next put_payload
        store.put_payload("exp_2", "SELECT 3", [{"v": 3}], ["users"], ttl_seconds=0)
        time.sleep(0.02)
        res = store.put_payload("live_2", "SELECT 4", [{"v": 4}], ["users"], ttl_seconds=60)
        self.assertEqual(res.evicted_cache_ids, ["exp_2"])

    def test_lru_eviction_by_entry_count(self) -> None:
        store = PayloadStore(db_path=self.db_path, max_entries=2, max_total_bytes=100000)
        store.put_payload("c1", "SELECT 1", [{"a": 1}], ["t1"])
        time.sleep(0.01)
        store.put_payload("c2", "SELECT 2", [{"a": 2}], ["t2"])
        time.sleep(0.01)
        # Access c1 so c2 becomes the least-recently-used entry
        self.assertIsNotNone(store.get_payload("c1"))
        time.sleep(0.01)

        res3 = store.put_payload("c3", "SELECT 3", [{"a": 3}], ["t3"])
        self.assertTrue(res3.stored)
        self.assertEqual(res3.evicted_cache_ids, ["c2"])
        self.assertIsNone(store.get_payload("c2"))
        self.assertEqual(store.get_cache_ids_by_table("t2"), [])
        self.assertIsNotNone(store.get_payload("c1"))
        self.assertIsNotNone(store.get_payload("c3"))

    def test_lru_eviction_by_total_bytes(self) -> None:
        store = PayloadStore(db_path=self.db_path, max_entries=10, max_total_bytes=120)
        store.put_payload("a", "SELECT 1", [{"v": "1" * 40}], ["t1"])
        time.sleep(0.01)
        store.put_payload("b", "SELECT 2", [{"v": "2" * 40}], ["t2"])
        time.sleep(0.01)
        # Adding "c" (~50 bytes) exceeds 120 bytes -> evicts "a"
        res_c = store.put_payload("c", "SELECT 3", [{"v": "3" * 40}], ["t3"])
        self.assertTrue(res_c.stored)
        self.assertEqual(res_c.evicted_cache_ids, ["a"])
        self.assertLessEqual(store.get_stats()["total_bytes"], 120)

    def test_delete_entries_and_clear(self) -> None:
        store = PayloadStore(db_path=self.db_path)
        store.put_payload("c1", "SELECT * FROM users", [{"id": 1}], ["users"])
        store.put_payload("c2", "SELECT * FROM orders JOIN users", [{"id": 2}], ["orders", "users"])
        store.put_payload("c3", "SELECT * FROM products", [{"id": 3}], ["products"])

        affected = store.get_cache_ids_by_tables(["users"])
        self.assertEqual(sorted(affected), ["c1", "c2"])
        deleted = store.delete_entries(affected)
        self.assertEqual(deleted, 2)
        self.assertEqual(store.get_cache_ids_by_table("users"), [])
        self.assertEqual(store.get_cache_ids_by_table("orders"), [])
        self.assertEqual(store.get_cache_ids_by_table("products"), ["c3"])

        cleared = store.clear()
        self.assertEqual(cleared, 1)
        self.assertEqual(store.get_stats()["entry_count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
