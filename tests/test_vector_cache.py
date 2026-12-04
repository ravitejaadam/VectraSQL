"""Fast unit tests for Phase 3 (vector_cache.py) using deterministic embeddings."""

import math
import unittest

import chromadb

from vector_cache import VectorCache


class _DeterministicEmbedder:
    """Simple deterministic unit-norm embedder for fast, offline unit testing."""

    _VOCAB = ("select", "users", "orders", "name", "age", "paid", "products")

    def encode(self, sentences: str | list[str], normalize_embeddings: bool = True):
        text = sentences if isinstance(sentences, str) else sentences[0]
        tokens = text.lower().replace(",", " ").split()
        vec = [float(sum(1 for t in tokens if word in t)) for word in self._VOCAB]
        if not any(vec):
            vec = [1.0] + [0.0] * (len(self._VOCAB) - 1)
        if normalize_embeddings:
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
        return vec


class TestVectorCache(unittest.TestCase):
    """Test VectorCache indexing, similarity search, thresholds, and deletion."""

    def setUp(self) -> None:
        self.client = chromadb.EphemeralClient()
        # Use a unique collection name per test to avoid cross-test bleed in EphemeralClient.
        self.collection_name = f"test_coll_{self._testMethodName}"
        self.cache = VectorCache(
            similarity_threshold=0.90,
            collection_name=self.collection_name,
            model=_DeterministicEmbedder(),
            client=self.client,
        )

    def tearDown(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

    def test_empty_search_and_validation(self) -> None:
        self.assertEqual(self.cache.count(), 0)
        self.assertEqual(self.cache.search_similar("SELECT * FROM users"), [])
        with self.assertRaises(ValueError):
            self.cache.embed_query("   ")
        with self.assertRaises(ValueError):
            self.cache.add_entry("", "SELECT 1")

    def test_add_search_threshold_and_metadata(self) -> None:
        self.cache.add_entry(
            "c1",
            "SELECT name, age FROM users",
            {"tables": ["users"]},
        )
        self.cache.add_entry(
            "c2",
            "SELECT id FROM orders WHERE status = 'paid'",
            {"tables": ["orders"]},
        )
        self.assertEqual(self.cache.count(), 2)

        # top_k larger than collection count should still work cleanly
        hits = self.cache.search_similar("SELECT name, age FROM users", top_k=10)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].cache_id, "c1")
        self.assertGreater(hits[0].similarity, 0.99)
        self.assertEqual(hits[0].normalized_sql, "SELECT name, age FROM users")
        self.assertEqual(hits[0].metadata["tables"], "users")

        # Unrelated query falls below 0.90 threshold
        miss = self.cache.search_similar("SELECT title FROM products")
        self.assertEqual(miss, [])

    def test_upsert_delete_and_clear(self) -> None:
        self.cache.add_entry("c1", "SELECT name FROM users", {"tables": ["users"]})
        self.cache.add_entry("c1", "SELECT age FROM users", {"tables": ["users"]})
        self.assertEqual(self.cache.count(), 1)

        hits = self.cache.search_similar("SELECT age FROM users")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].normalized_sql, "SELECT age FROM users")

        self.cache.add_entry("c2", "SELECT id FROM orders", {"tables": ["orders"]})
        self.assertEqual(self.cache.count(), 2)
        self.assertEqual(self.cache.delete_entries(["c1"]), 1)
        self.assertEqual(self.cache.count(), 1)

        cleared = self.cache.clear()
        self.assertEqual(cleared, 1)
        self.assertEqual(self.cache.count(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
