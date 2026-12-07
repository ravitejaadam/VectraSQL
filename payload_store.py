"""Phase 2: SQLite payload store with size/row caps, TTL expiration, and LRU eviction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time as dt_time
from decimal import Decimal
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _json_default(obj: Any) -> Any:
    """Serialize common MySQL/Python types that standard json.dumps does not handle."""
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, (datetime, date, dt_time)):
        return obj.isoformat()
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


@dataclass
class PutResult:
    """Outcome of attempting to cache a query result payload."""

    stored: bool
    cache_id: str
    evicted_cache_ids: list[str]
    payload_bytes: int = 0
    row_count: int = 0
    reason: str | None = None


class PayloadStore:
    """Manages cached query result payloads and table dependencies in SQLite."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        max_payload_bytes: int | None = None,
        max_payload_rows: int | None = None,
        default_ttl_seconds: int | None = None,
        max_total_bytes: int | None = None,
        max_entries: int | None = None,
    ) -> None:
        self.db_path = str(
            db_path if db_path is not None else (os.getenv("SQLITE_CACHE_PATH") or "./cache.db")
        )
        self.max_payload_bytes = (
            max_payload_bytes
            if max_payload_bytes is not None
            else _env_int("MAX_PAYLOAD_BYTES", 524288)
        )
        self.max_payload_rows = (
            max_payload_rows
            if max_payload_rows is not None
            else _env_int("MAX_PAYLOAD_ROWS", 500)
        )
        self.default_ttl_seconds = (
            default_ttl_seconds
            if default_ttl_seconds is not None
            else _env_int("DEFAULT_TTL_SECONDS", 300)
        )
        self.max_total_bytes = (
            max_total_bytes
            if max_total_bytes is not None
            else _env_int("MAX_CACHE_TOTAL_BYTES", 50 * 1024 * 1024)
        )
        self.max_entries = (
            max_entries
            if max_entries is not None
            else _env_int("MAX_CACHE_ENTRIES", 1000)
        )
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cache_entries (
                        cache_id TEXT PRIMARY KEY,
                        normalized_sql TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        payload_bytes INTEGER NOT NULL,
                        row_count INTEGER NOT NULL,
                        created_at REAL NOT NULL,
                        expires_at REAL NOT NULL,
                        last_accessed_at REAL NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cache_table_deps (
                        cache_id TEXT NOT NULL,
                        table_name TEXT NOT NULL,
                        PRIMARY KEY (cache_id, table_name),
                        FOREIGN KEY (cache_id) REFERENCES cache_entries(cache_id) ON DELETE CASCADE
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_cache_table_deps_table_name
                    ON cache_table_deps(table_name);
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_cache_entries_lru
                    ON cache_entries(last_accessed_at ASC);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _purge_expired_locked(self, conn: sqlite3.Connection, now: float) -> list[str]:
        rows = conn.execute(
            "SELECT cache_id FROM cache_entries WHERE expires_at <= ?",
            (now,),
        ).fetchall()
        expired_ids = [row["cache_id"] for row in rows]
        if expired_ids:
            placeholders = ",".join("?" for _ in expired_ids)
            conn.execute(
                f"DELETE FROM cache_entries WHERE cache_id IN ({placeholders})",
                expired_ids,
            )
        return expired_ids

    def put_payload(
        self,
        cache_id: str,
        normalized_sql: str,
        rows: list[dict[str, Any]],
        tables: list[str] | None = None,
        ttl_seconds: int | None = None,
    ) -> PutResult:
        """Store a query result payload if within size/row caps, evicting LRU entries if needed."""
        row_count = len(rows)
        if row_count > self.max_payload_rows:
            return PutResult(
                stored=False,
                cache_id=cache_id,
                evicted_cache_ids=[],
                row_count=row_count,
                reason=f"row_count {row_count} exceeds MAX_PAYLOAD_ROWS ({self.max_payload_rows})",
            )

        payload_json = json.dumps(rows, default=_json_default, separators=(",", ":"))
        payload_bytes = len(payload_json.encode("utf-8"))
        if payload_bytes > self.max_payload_bytes:
            return PutResult(
                stored=False,
                cache_id=cache_id,
                evicted_cache_ids=[],
                payload_bytes=payload_bytes,
                row_count=row_count,
                reason=f"payload_bytes {payload_bytes} exceeds MAX_PAYLOAD_BYTES ({self.max_payload_bytes})",
            )

        if payload_bytes > self.max_total_bytes or self.max_entries <= 0:
            return PutResult(
                stored=False,
                cache_id=cache_id,
                evicted_cache_ids=[],
                payload_bytes=payload_bytes,
                row_count=row_count,
                reason="payload exceeds total cache capacity",
            )

        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        now = time.time()
        expires_at = now + max(0, ttl)
        clean_tables = sorted({t.strip().lower() for t in (tables or []) if t and t.strip()})

        evicted_ids: list[str] = []
        with self._lock:
            conn = self._connect()
            try:
                # Reclaim expired entries first before considering live LRU evictions.
                evicted_ids.extend(self._purge_expired_locked(conn, now))

                # Remove previous version of the same cache_id if updating in place.
                conn.execute("DELETE FROM cache_entries WHERE cache_id = ?", (cache_id,))

                stats = conn.execute(
                    "SELECT COUNT(*) AS cnt, COALESCE(SUM(payload_bytes), 0) AS total_bytes FROM cache_entries"
                ).fetchone()
                current_count = int(stats["cnt"])
                current_bytes = int(stats["total_bytes"])

                if (
                    current_count + 1 > self.max_entries
                    or current_bytes + payload_bytes > self.max_total_bytes
                ):
                    candidates = conn.execute(
                        """
                        SELECT cache_id, payload_bytes
                        FROM cache_entries
                        ORDER BY last_accessed_at ASC, created_at ASC, rowid ASC
                        """
                    ).fetchall()
                    to_evict: list[str] = []
                    for cand in candidates:
                        if (
                            current_count + 1 <= self.max_entries
                            and current_bytes + payload_bytes <= self.max_total_bytes
                        ):
                            break
                        to_evict.append(cand["cache_id"])
                        current_count -= 1
                        current_bytes -= int(cand["payload_bytes"])

                    if to_evict:
                        placeholders = ",".join("?" for _ in to_evict)
                        conn.execute(
                            f"DELETE FROM cache_entries WHERE cache_id IN ({placeholders})",
                            to_evict,
                        )
                        evicted_ids.extend(to_evict)

                conn.execute(
                    """
                    INSERT INTO cache_entries (
                        cache_id, normalized_sql, payload_json, payload_bytes,
                        row_count, created_at, expires_at, last_accessed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cache_id,
                        normalized_sql,
                        payload_json,
                        payload_bytes,
                        row_count,
                        now,
                        expires_at,
                        now,
                    ),
                )

                if clean_tables:
                    conn.executemany(
                        "INSERT INTO cache_table_deps (cache_id, table_name) VALUES (?, ?)",
                        [(cache_id, tbl) for tbl in clean_tables],
                    )

                conn.commit()
            finally:
                conn.close()

        return PutResult(
            stored=True,
            cache_id=cache_id,
            evicted_cache_ids=evicted_ids,
            payload_bytes=payload_bytes,
            row_count=row_count,
        )

    def _get_payload_internal(
        self,
        cache_id: str,
        expected_normalized_sql: str | None = None,
    ) -> list[dict[str, Any]] | None:
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT normalized_sql, payload_json, expires_at FROM cache_entries WHERE cache_id = ?",
                    (cache_id,),
                ).fetchone()
                if row is None:
                    return None

                if float(row["expires_at"]) <= now:
                    conn.execute("DELETE FROM cache_entries WHERE cache_id = ?", (cache_id,))
                    conn.commit()
                    return None

                if (
                    expected_normalized_sql is not None
                    and row["normalized_sql"] != expected_normalized_sql
                ):
                    return None

                conn.execute(
                    "UPDATE cache_entries SET last_accessed_at = ? WHERE cache_id = ?",
                    (now, cache_id),
                )
                conn.commit()
                payload_json = row["payload_json"]
            finally:
                conn.close()

        return json.loads(payload_json)

    def get_payload(self, cache_id: str) -> list[dict[str, Any]] | None:
        """Fetch cached rows for cache_id if present and unexpired; updates LRU access time."""
        return self._get_payload_internal(cache_id)

    def get_exact_payload(
        self,
        cache_id: str,
        normalized_sql: str,
    ) -> list[dict[str, Any]] | None:
        """Fetch cached rows only when cache_id matches the exact normalized_sql and is unexpired."""
        return self._get_payload_internal(cache_id, expected_normalized_sql=normalized_sql)

    def get_cache_ids_by_table(self, table_name: str) -> list[str]:
        """Return all cache_ids that depend on the given table name."""
        clean_name = table_name.strip().lower()
        if not clean_name:
            return []
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT DISTINCT cache_id FROM cache_table_deps WHERE table_name = ?",
                    (clean_name,),
                ).fetchall()
                return [row["cache_id"] for row in rows]
            finally:
                conn.close()

    def get_cache_ids_by_tables(self, tables: list[str]) -> list[str]:
        """Return all distinct cache_ids that depend on any table in the provided list."""
        clean_tables = sorted({t.strip().lower() for t in tables if t and t.strip()})
        if not clean_tables:
            return []
        placeholders = ",".join("?" for _ in clean_tables)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT DISTINCT cache_id FROM cache_table_deps WHERE table_name IN ({placeholders})",
                    clean_tables,
                ).fetchall()
                return [row["cache_id"] for row in rows]
            finally:
                conn.close()

    def delete_entries(self, cache_ids: list[str]) -> int:
        """Delete the specified cache_ids from SQLite (cascading table dependencies)."""
        unique_ids = list(dict.fromkeys(cid for cid in cache_ids if cid))
        if not unique_ids:
            return 0
        placeholders = ",".join("?" for _ in unique_ids)
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    f"DELETE FROM cache_entries WHERE cache_id IN ({placeholders})",
                    unique_ids,
                )
                conn.commit()
                return cursor.rowcount
            finally:
                conn.close()

    def purge_expired(self) -> list[str]:
        """Delete all expired cache entries and return their cache_ids."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                expired_ids = self._purge_expired_locked(conn, now)
                conn.commit()
                return expired_ids
            finally:
                conn.close()

    def clear(self) -> int:
        """Delete all cached entries and return the number of rows removed."""
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute("DELETE FROM cache_entries")
                conn.commit()
                return cursor.rowcount
            finally:
                conn.close()

    def get_stats(self) -> dict[str, Any]:
        """Return current cache entry count, stored byte size, and limits."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT COUNT(*) AS entry_count, COALESCE(SUM(payload_bytes), 0) AS total_bytes FROM cache_entries"
                ).fetchone()
                return {
                    "entry_count": int(row["entry_count"]),
                    "total_bytes": int(row["total_bytes"]),
                    "max_payload_bytes": self.max_payload_bytes,
                    "max_payload_rows": self.max_payload_rows,
                    "default_ttl_seconds": self.default_ttl_seconds,
                    "max_total_bytes": self.max_total_bytes,
                    "max_entries": self.max_entries,
                }
            finally:
                conn.close()


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_cache.db"
        store = PayloadStore(
            db_path=db_file,
            max_payload_bytes=500,
            max_payload_rows=3,
            default_ttl_seconds=60,
            max_total_bytes=1000,
            max_entries=2,
        )

        # 1. Put & Get
        res1 = store.put_payload("c1", "SELECT * FROM users", [{"id": 1, "name": "Alice"}], ["users"])
        assert res1.stored and not res1.evicted_cache_ids
        assert store.get_payload("c1") == [{"id": 1, "name": "Alice"}]

        # 2. Row cap rejection
        res_big_rows = store.put_payload(
            "c_big_rows", "SELECT * FROM users", [{"id": i} for i in range(4)], ["users"]
        )
        assert not res_big_rows.stored

        # 3. Byte cap rejection
        res_big_bytes = store.put_payload(
            "c_big_bytes", "SELECT * FROM users", [{"blob": "x" * 600}], ["users"]
        )
        assert not res_big_bytes.stored

        # 4. LRU eviction (max_entries=2): touch c1 after adding c2 so c2 becomes LRU
        time.sleep(0.01)
        res2 = store.put_payload("c2", "SELECT * FROM orders", [{"id": 10}], ["orders"])
        assert res2.stored
        time.sleep(0.01)
        assert store.get_payload("c1") is not None  # Refresh c1's last_accessed_at
        time.sleep(0.01)
        res3 = store.put_payload("c3", "SELECT * FROM products", [{"id": 99}], ["products"])
        assert res3.stored and res3.evicted_cache_ids == ["c2"]
        assert store.get_payload("c2") is None
        assert store.get_payload("c1") is not None

        # 5. Table dependency lookup & delete
        assert store.get_cache_ids_by_table("users") == ["c1"]
        assert sorted(store.get_cache_ids_by_tables(["users", "products"])) == ["c1", "c3"]
        assert store.delete_entries(["c1"]) == 1
        assert store.get_cache_ids_by_table("users") == []

        # 6. TTL expiration
        store.put_payload("c_exp", "SELECT 1", [{"x": 1}], ["misc"], ttl_seconds=0)
        time.sleep(0.01)
        assert store.get_payload("c_exp") is None

        print("Phase 2 self-tests passed:", store.get_stats())
