"""End-to-end unit tests for Phase 6 (main.py) using FastAPI TestClient and fake async MySQL pool."""

from contextlib import asynccontextmanager
import math
from pathlib import Path
import tempfile
import unittest

import chromadb
from fastapi.testclient import TestClient

from main import create_app, parse_database_url
from payload_store import PayloadStore
from vector_cache import VectorCache


class _SqlAwareDummyEmbedder:
    """Deterministic embedder where age > 30 and age > 31 remain very close to test guardrails."""

    _TOKENS = ("select", "id", "name", "age", "from", "users", "where", "orders", "products")

    def encode(self, sentences: str | list[str], normalize_embeddings: bool = True):
        text = (sentences if isinstance(sentences, str) else sentences[0]).lower()
        vec = [float(text.count(tok) + 0.01) for tok in self._TOKENS]
        norm = math.sqrt(sum(v * v for v in vec))
        if normalize_embeddings and norm > 0:
            vec = [v / norm for v in vec]
        return vec


class _FakeCursor:
    def __init__(self, db_state: dict) -> None:
        self._db = db_state
        self.rowcount = 0
        self.description = None
        self._results: list[dict] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, sql: str) -> None:
        self._db["executed_sql"].append(sql)
        low = sql.strip().lower()
        if low.startswith("select 1"):
            self.description = [("ok",)]
            self._results = [{"ok": 1}]
            return

        if low.startswith("show tables"):
            self.description = [("Tables_in_semquery_test",)]
            self._results = [{"Tables_in_semquery_test": "users"}]
            return

        if low.startswith("update users"):
            for row in self._db["users"]:
                if row["id"] == 1:
                    row["age"] = 35
            self.rowcount = 1
            self.description = None
            return

        if low.startswith("select"):
            self.description = [("id",), ("name",), ("age",)]
            if "age > 31" in low:
                self._results = [dict(r) for r in self._db["users"] if r["age"] > 31]
            elif "age > 30" in low:
                self._results = [dict(r) for r in self._db["users"] if r["age"] > 30]
            else:
                self._results = [dict(r) for r in self._db["users"]]
            return

        self.rowcount = 0
        self.description = None

    async def fetchall(self) -> list[dict]:
        return list(self._results)


class _FakeConn:
    def __init__(self, db_state: dict) -> None:
        self._db = db_state

    def cursor(self):
        return _FakeCursor(self._db)


class _FakePool:
    def __init__(self) -> None:
        self.state = {
            "users": [
                {"id": 1, "name": "Alice", "age": 31},
                {"id": 2, "name": "Bob", "age": 40},
                {"id": 3, "name": "Cara", "age": 25},
            ],
            "executed_sql": [],
        }

    @asynccontextmanager
    async def acquire(self):
        yield _FakeConn(self.state)


class TestMainProxy(unittest.TestCase):
    """Test FastAPI proxy endpoints, cache lifecycle, guardrails, and invalidation."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.store = PayloadStore(
            db_path=Path(self._tmpdir.name) / "cache.db",
            max_payload_rows=10,
        )
        self.chroma_client = chromadb.EphemeralClient()
        self.collection_name = f"main_test_{self._testMethodName}"
        self.vcache = VectorCache(
            similarity_threshold=0.92,
            collection_name=self.collection_name,
            model=_SqlAwareDummyEmbedder(),
            client=self.chroma_client,
        )
        self.pool = _FakePool()
        self.app = create_app(
            payload_store=self.store,
            vector_cache=self.vcache,
            mysql_pool=self.pool,
        )
        self._client_cm = TestClient(self.app)
        self.client = self._client_cm.__enter__()

    def tearDown(self) -> None:
        self._client_cm.__exit__(None, None, None)
        try:
            self.chroma_client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._tmpdir.cleanup()

    def test_parse_database_url(self) -> None:
        cfg = parse_database_url("mysql://root:p%40ss@127.0.0.1:3307/semquery_test")
        self.assertEqual(cfg["user"], "root")
        self.assertEqual(cfg["password"], "p@ss")
        self.assertEqual(cfg["host"], "127.0.0.1")
        self.assertEqual(cfg["port"], 3307)
        self.assertEqual(cfg["db"], "semquery_test")

        with self.assertRaises(ValueError):
            parse_database_url("postgres://localhost/db")

    def test_health_and_bad_sql_400(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["mysql"], "connected")

        bad = self.client.post("/query", json={"sql": "SELECT * FROM ("})
        self.assertEqual(bad.status_code, 400)

    def test_cache_miss_semantic_hit_projection_and_guardrail_reject(self) -> None:
        # 1. Miss -> hits live DB and caches
        r1 = self.client.post("/query", json={"sql": "SELECT id, name, age FROM users WHERE age > 30"})
        self.assertEqual(r1.status_code, 200)
        j1 = r1.json()
        self.assertEqual(j1["source"], "database_live")
        self.assertTrue(j1["cached"])
        self.assertEqual(len(j1["data"]), 2)

        # 2. Aliased variant -> semantic_cache hit without touching MySQL again
        before_count = len(self.pool.state["executed_sql"])
        r2 = self.client.post(
            "/query",
            json={"sql": "select u.id, u.name from Users u where u.age > 30"},
        )
        self.assertEqual(r2.status_code, 200)
        j2 = r2.json()
        self.assertEqual(j2["source"], "semantic_cache")
        self.assertEqual(len(self.pool.state["executed_sql"]), before_count)
        # Subset projection trims 'age' cleanly
        self.assertEqual(list(j2["data"][0].keys()), ["id", "name"])

        # 3. Boundary shift age > 31 -> high vector similarity, but blocked by guardrails!
        r3 = self.client.post("/query", json={"sql": "SELECT id, name, age FROM users WHERE age > 31"})
        self.assertEqual(r3.status_code, 200)
        j3 = r3.json()
        self.assertEqual(j3["source"], "database_live")
        self.assertEqual([row["name"] for row in j3["data"]], ["Bob"])

    def test_write_invalidation_other_passthrough_and_clear(self) -> None:
        # Seed cache
        r1 = self.client.post("/query", json={"sql": "SELECT id, name, age FROM users WHERE age > 30"})
        cached_id = r1.json()["cache_id"]
        self.assertIsNotNone(cached_id)

        # Write invalidates cached query
        w = self.client.post("/query", json={"sql": "UPDATE users SET age = 35 WHERE id = 1"})
        self.assertEqual(w.status_code, 200)
        wj = w.json()
        self.assertEqual(wj["source"], "database_live")
        self.assertEqual(wj["rows_affected"], 1)
        self.assertIn(cached_id, wj["invalidated_cache_ids"])

        # Next read must hit live DB again
        r2 = self.client.post("/query", json={"sql": "SELECT id, name, age FROM users WHERE age > 30"})
        self.assertEqual(r2.json()["source"], "database_live")
        self.assertEqual(r2.json()["data"][0]["age"], 35)

        # Other statement passthrough
        o = self.client.post("/query", json={"sql": "SHOW TABLES"})
        self.assertEqual(o.status_code, 200)
        self.assertEqual(o.json()["query_type"], "other")

        # Clear cache wipes both stores
        clr = self.client.post("/cache/clear")
        self.assertEqual(clr.status_code, 200)
        self.assertEqual(clr.json()["status"], "cleared")
        self.assertEqual(self.store.get_stats()["entry_count"], 0)
        self.assertEqual(self.vcache.count(), 0)

    def test_l1_fast_path_skips_vector_search(self) -> None:
        # Warm cache
        r1 = self.client.post("/query", json={"sql": "SELECT id, name, age FROM users WHERE age > 30"})
        self.assertEqual(r1.json()["source"], "database_live")

        # Spy on vector_cache.search_similar
        search_calls = []
        orig_search = self.vcache.search_similar

        def _tracked_search(*args, **kwargs):
            search_calls.append(args[0])
            return orig_search(*args, **kwargs)

        self.vcache.search_similar = _tracked_search

        # Exact/reformatted query hits L1 SQLite directly without invoking vector search
        r_l1 = self.client.post(
            "/query",
            json={"sql": "  select ID, Name, Age from Users where age > 30 -- L1 hit  "},
        )
        self.assertEqual(r_l1.status_code, 200)
        self.assertEqual(r_l1.json()["source"], "semantic_cache")
        self.assertEqual(r_l1.json()["similarity"], 1.0)
        self.assertEqual(len(search_calls), 0)

        # Different phrasing/alias falls through L1 to L2 vector search + guardrails
        r_l2 = self.client.post(
            "/query",
            json={"sql": "SELECT u.id, u.name FROM users AS u WHERE u.age > 30"},
        )
        self.assertEqual(r_l2.status_code, 200)
        self.assertEqual(r_l2.json()["source"], "semantic_cache")
        self.assertEqual(len(search_calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
