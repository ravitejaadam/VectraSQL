"""Phase 7: End-to-end correctness tests and latency/QPS benchmarks for SemQuery."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import math
import os
import time
from typing import Any

import aiomysql
from dotenv import load_dotenv
import httpx

from main import _serialize_rows, parse_database_url

load_dotenv()


@dataclass
class LatencyStats:
    """Summary latency (ms) and throughput (QPS) metrics."""

    label: str
    count: int
    total_seconds: float
    avg_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    qps: float


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def compute_latency_stats(label: str, durations_sec: list[float], total_seconds: float) -> LatencyStats:
    """Compute avg, p50, p95, p99 (ms) and QPS from per-request durations."""
    ms = sorted(d * 1000.0 for d in durations_sec)
    count = len(ms)
    avg_ms = (sum(ms) / count) if count else 0.0
    qps = (count / total_seconds) if total_seconds > 0 else 0.0
    return LatencyStats(
        label=label,
        count=count,
        total_seconds=total_seconds,
        avg_ms=avg_ms,
        p50_ms=_percentile(ms, 50.0),
        p95_ms=_percentile(ms, 95.0),
        p99_ms=_percentile(ms, 99.0),
        qps=qps,
    )


async def _direct_mysql_query(pool: aiomysql.Pool, sql: str) -> list[dict[str, Any]]:
    async with pool.acquire() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql)
            rows = await cur.fetchall()
            return _serialize_rows(rows or [])


async def _post_query(client: httpx.AsyncClient, base_url: str, sql: str) -> dict[str, Any]:
    resp = await client.post(f"{base_url}/query", json={"sql": sql})
    resp.raise_for_status()
    return resp.json()


async def _seed_benchmark_table(client: httpx.AsyncClient, base_url: str) -> None:
    await _post_query(client, base_url, "DROP TABLE IF EXISTS semquery_bench_users")
    await _post_query(
        client,
        base_url,
        """
        CREATE TABLE semquery_bench_users (
            id INT PRIMARY KEY,
            name VARCHAR(100) NOT NULL,
            email VARCHAR(150) NOT NULL,
            age INT NOT NULL,
            city VARCHAR(80) NOT NULL
        )
        """,
    )
    cities = ("Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune")
    values = []
    for i in range(1, 201):
        age = 20 + (i % 45)
        city = cities[i % len(cities)]
        values.append(f"({i}, 'User_{i}', 'user{i}@example.com', {age}, '{city}')")
    insert_sql = (
        "INSERT INTO semquery_bench_users (id, name, email, age, city) VALUES "
        + ", ".join(values)
    )
    await _post_query(client, base_url, insert_sql)


def _rows_equal(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    return a == b


async def run_correctness_tests(
    client: httpx.AsyncClient,
    base_url: str,
    pool: aiomysql.Pool | None,
) -> None:
    """Verify semantic hits, guardrail rejections, and write invalidation end-to-end."""
    print("\n=== Running End-to-End Correctness Tests ===")
    clear_resp = await client.post(f"{base_url}/cache/clear")
    clear_resp.raise_for_status()

    # 1. Cold miss -> live DB, then exact & reformatted queries -> semantic_cache
    q_base = "SELECT id, name, age, city FROM semquery_bench_users WHERE age > 30"
    r1 = await _post_query(client, base_url, q_base)
    assert r1["source"] == "database_live", f"Expected live miss, got {r1['source']}"
    assert r1["cached"] is True, "Expected eligible query result to be cached"

    if pool is not None:
        live_rows = await _direct_mysql_query(pool, q_base)
        assert _rows_equal(r1["data"], live_rows), "Initial proxy output differed from direct MySQL"

    q_reformatted = "  select ID, Name, Age, City from SemQuery_Bench_Users where Age > 30 /* cached check */ "
    r2 = await _post_query(client, base_url, q_reformatted)
    assert r2["source"] == "semantic_cache", f"Expected semantic_cache hit, got {r2}"
    assert _rows_equal(r2["data"], r1["data"]), "Cached rows did not match live rows"
    print(f"[PASS] Exact/reformatted semantic hit (similarity={r2['similarity']}, rows={r2['row_count']})")

    # 2. Reordered AND predicates check (accuracy guaranteed; logs cache vs live source)
    q_and_1 = "SELECT id, name, age FROM semquery_bench_users WHERE city = 'Delhi' AND age > 25"
    q_and_2 = "SELECT id, name, age FROM semquery_bench_users WHERE age > 25 AND city = 'Delhi'"
    ra1 = await _post_query(client, base_url, q_and_1)
    ra2 = await _post_query(client, base_url, q_and_2)
    assert _rows_equal(ra2["data"], ra1["data"]), "Reordered AND query returned mismatched data"
    print(f"[PASS] Reordered AND query accuracy verified (source={ra2['source']})")

    # 3. Guardrail rejection: filter boundary shift (age > 30 vs age > 31)
    q_boundary = "SELECT id, name, age, city FROM semquery_bench_users WHERE age > 31"
    r3 = await _post_query(client, base_url, q_boundary)
    assert r3["source"] == "database_live", f"Guardrail failed to block age > 31 vs age > 30: {r3}"
    if pool is not None:
        live_31 = await _direct_mysql_query(pool, q_boundary)
        assert _rows_equal(r3["data"], live_31), "Boundary shift query mismatched direct MySQL"
    print(f"[PASS] Guardrail blocked boundary shift age > 31 vs age > 30 (rows={r3['row_count']})")

    # 4. Guardrail rejection: missing projected column (email)
    await _post_query(client, base_url, "SELECT id, name FROM semquery_bench_users WHERE age > 55")
    r_proj = await _post_query(
        client, base_url, "SELECT id, name, email FROM semquery_bench_users WHERE age > 55"
    )
    assert r_proj["source"] == "database_live", f"Guardrail failed to reject missing column: {r_proj}"
    assert "email" in r_proj["data"][0], "Expected email column from live DB"
    print("[PASS] Guardrail rejected partial projection missing 'email'")

    # 5. Write invalidation (UPDATE -> invalidates dependent cache -> fresh live read)
    upd = await _post_query(
        client, base_url, "UPDATE semquery_bench_users SET age = 99 WHERE id = 1"
    )
    assert upd["source"] == "database_live"
    assert len(upd["invalidated_cache_ids"]) >= 1, "Expected UPDATE to invalidate cached reads"

    r_after_upd = await _post_query(client, base_url, q_base)
    assert r_after_upd["source"] == "database_live", "Expected live query after write invalidation"
    row_1 = next((row for row in r_after_upd["data"] if row["id"] == 1), None)
    assert row_1 is not None and row_1["age"] == 99, "Updated row age=99 not visible after invalidation"
    print(f"[PASS] UPDATE invalidated {len(upd['invalidated_cache_ids'])} entries; fresh age=99 returned")

    # 6. INSERT & DELETE invalidation
    await _post_query(client, base_url, q_base)  # re-warm cache
    ins = await _post_query(
        client,
        base_url,
        "INSERT INTO semquery_bench_users (id, name, email, age, city) VALUES (999, 'Temp', 't@e.com', 50, 'Pune')",
    )
    assert len(ins["invalidated_cache_ids"]) >= 1, "Expected INSERT to invalidate cached reads"
    r_after_ins = await _post_query(client, base_url, q_base)
    assert r_after_ins["source"] == "database_live"
    assert any(row["id"] == 999 for row in r_after_ins["data"])

    dele = await _post_query(
        client, base_url, "DELETE FROM semquery_bench_users WHERE id = 999"
    )
    assert len(dele["invalidated_cache_ids"]) >= 1, "Expected DELETE to invalidate cached reads"
    r_after_del = await _post_query(client, base_url, q_base)
    assert r_after_del["source"] == "database_live"
    assert not any(row["id"] == 999 for row in r_after_del["data"])
    print("[PASS] INSERT and DELETE invalidations verified")


async def run_latency_benchmarks(
    client: httpx.AsyncClient,
    base_url: str,
    pool: aiomysql.Pool | None,
    iterations: int,
    bench_sql: str | None = None,
) -> list[LatencyStats]:
    """Benchmark Direct MySQL vs SemQuery cache miss vs SemQuery semantic cache hits."""
    if bench_sql is None:
        bench_sql = (
            "SELECT id, name, email, age, city FROM semquery_bench_users "
            "WHERE age > 30 AND city = 'Mumbai' ORDER BY id ASC"
        )
    results: list[LatencyStats] = []

    # 1. Direct MySQL benchmark
    if pool is not None:
        for _ in range(5):
            await _direct_mysql_query(pool, bench_sql)

        direct_times: list[float] = []
        t_start = time.perf_counter()
        for _ in range(iterations):
            t0 = time.perf_counter()
            await _direct_mysql_query(pool, bench_sql)
            direct_times.append(time.perf_counter() - t0)
        direct_total = time.perf_counter() - t_start
        results.append(compute_latency_stats("Direct MySQL (aiomysql)", direct_times, direct_total))

    # 2. SemQuery cold cache miss benchmark (capped at 20 iterations due to clear overhead)
    miss_iters = min(iterations, 20)
    miss_times: list[float] = []
    miss_total = 0.0
    for _ in range(miss_iters):
        clr = await client.post(f"{base_url}/cache/clear")
        clr.raise_for_status()
        t0 = time.perf_counter()
        res = await _post_query(client, base_url, bench_sql)
        elapsed = time.perf_counter() - t0
        assert res["source"] == "database_live"
        miss_times.append(elapsed)
        miss_total += elapsed
    results.append(compute_latency_stats("SemQuery Cache Miss", miss_times, miss_total))

    # 3. SemQuery semantic cache hit benchmark
    # Ensure entry is warmed, then run warmup + measured hits
    await _post_query(client, base_url, bench_sql)
    for _ in range(5):
        warm = await _post_query(client, base_url, bench_sql)
        assert warm["source"] == "semantic_cache"

    hit_times: list[float] = []
    t_start = time.perf_counter()
    for _ in range(iterations):
        t0 = time.perf_counter()
        res = await _post_query(client, base_url, bench_sql)
        hit_times.append(time.perf_counter() - t0)
        assert res["source"] == "semantic_cache"
    hit_total = time.perf_counter() - t_start
    results.append(compute_latency_stats("SemQuery Semantic Hit", hit_times, hit_total))

    return results


def print_benchmark_table(
    stats_list: list[LatencyStats],
    title: str = "Latency & Throughput Benchmark",
) -> None:
    """Print a clean comparison table of avg/p50/p95/p99 latency and QPS."""
    print(f"\n=== {title} ===")
    header = (
        f"{'Path':<26} | {'N':>4} | {'Avg (ms)':>9} | {'p50 (ms)':>9} | "
        f"{'p95 (ms)':>9} | {'p99 (ms)':>9} | {'QPS':>8}"
    )
    print(header)
    print("-" * len(header))
    for s in stats_list:
        print(
            f"{s.label:<26} | {s.count:>4} | {s.avg_ms:>9.2f} | {s.p50_ms:>9.2f} | "
            f"{s.p95_ms:>9.2f} | {s.p99_ms:>9.2f} | {s.qps:>8.2f}"
        )

    direct = next((s for s in stats_list if s.label.startswith("Direct MySQL")), None)
    hit = next((s for s in stats_list if s.label.startswith("SemQuery Semantic Hit")), None)
    if direct and hit and hit.avg_ms > 0:
        speedup = direct.avg_ms / hit.avg_ms
        print(f"\nAvg latency ratio (Direct MySQL / Semantic Hit): {speedup:.2f}x")


async def _seed_heavy_tables(
    client: httpx.AsyncClient,
    base_url: str,
    pool: aiomysql.Pool | None,
    num_customers: int,
    num_orders: int,
) -> None:
    print(
        f"\nSeeding heavy benchmark tables ({num_customers:,} customers, {num_orders:,} orders)..."
    )
    t0 = time.perf_counter()
    await _post_query(client, base_url, "DROP TABLE IF EXISTS semquery_bench_orders")
    await _post_query(client, base_url, "DROP TABLE IF EXISTS semquery_bench_customers")
    await _post_query(
        client,
        base_url,
        """
        CREATE TABLE semquery_bench_customers (
            id INT PRIMARY KEY,
            name VARCHAR(100) NOT NULL,
            city VARCHAR(80) NOT NULL,
            tier VARCHAR(20) NOT NULL
        )
        """,
    )
    await _post_query(
        client,
        base_url,
        """
        CREATE TABLE semquery_bench_orders (
            id INT PRIMARY KEY,
            customer_id INT NOT NULL,
            category VARCHAR(40) NOT NULL,
            status VARCHAR(20) NOT NULL,
            amount DECIMAL(10, 2) NOT NULL
        )
        """,
    )

    cities = ("Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune")
    tiers = ("Bronze", "Silver", "Gold", "Platinum")
    categories = ("Electronics", "Books", "Fashion", "Home", "Grocery")
    statuses = ("completed", "pending", "cancelled", "completed", "completed")

    cust_rows = [
        (i, f"Cust_{i}", cities[i % len(cities)], tiers[i % len(tiers)])
        for i in range(1, num_customers + 1)
    ]
    order_rows = [
        (
            i,
            1 + ((i * 7) % num_customers),
            categories[i % len(categories)],
            statuses[i % len(statuses)],
            round(10.0 + ((i * 13) % 490) + 0.5, 2),
        )
        for i in range(1, num_orders + 1)
    ]

    if pool is not None:
        async with pool.acquire() as conn:
            async with conn.cursor() as cur:
                for start in range(0, len(cust_rows), 5000):
                    await cur.executemany(
                        "INSERT INTO semquery_bench_customers (id, name, city, tier) VALUES (%s, %s, %s, %s)",
                        cust_rows[start : start + 5000],
                    )
                for start in range(0, len(order_rows), 5000):
                    await cur.executemany(
                        "INSERT INTO semquery_bench_orders (id, customer_id, category, status, amount) VALUES (%s, %s, %s, %s, %s)",
                        order_rows[start : start + 5000],
                    )
    else:
        for start in range(0, len(cust_rows), 2000):
            vals = ", ".join(f"({r[0]}, '{r[1]}', '{r[2]}', '{r[3]}')" for r in cust_rows[start : start + 2000])
            await _post_query(
                client,
                base_url,
                f"INSERT INTO semquery_bench_customers (id, name, city, tier) VALUES {vals}",
            )
        for start in range(0, len(order_rows), 2000):
            vals = ", ".join(
                f"({r[0]}, {r[1]}, '{r[2]}', '{r[3]}', {r[4]})" for r in order_rows[start : start + 2000]
            )
            await _post_query(
                client,
                base_url,
                f"INSERT INTO semquery_bench_orders (id, customer_id, category, status, amount) VALUES {vals}",
            )

    print(f"Seeded heavy tables in {time.perf_counter() - t0:.2f}s.")


async def run_heavy_suite(
    client: httpx.AsyncClient,
    base_url: str,
    pool: aiomysql.Pool | None,
    args: argparse.Namespace,
) -> None:
    """Run complex JOIN + GROUP BY + HAVING + ORDER BY benchmark over large tables."""
    heavy_sql = (
        "SELECT c.city, c.tier, o.category, COUNT(*) AS order_count, "
        "ROUND(SUM(o.amount), 2) AS total_revenue, ROUND(AVG(o.amount), 2) AS avg_order_value "
        "FROM semquery_bench_orders AS o "
        "INNER JOIN semquery_bench_customers AS c ON o.customer_id = c.id "
        "WHERE o.status = 'completed' AND o.amount > 50 "
        "GROUP BY c.city, c.tier, o.category "
        "HAVING COUNT(*) > 10 "
        "ORDER BY total_revenue DESC "
        "LIMIT 50"
    )
    paraphrased_heavy_sql = (
        "SELECT c.city, c.tier, o.category, COUNT(*) AS order_count, "
        "ROUND(SUM(o.amount), 2) AS total_revenue, ROUND(AVG(o.amount), 2) AS avg_order_value "
        "FROM semquery_bench_orders o "
        "JOIN semquery_bench_customers c ON c.id = o.customer_id "
        "WHERE o.amount > 50 AND o.status = 'completed' "
        "GROUP BY c.city, c.tier, o.category "
        "HAVING COUNT(*) > 10 "
        "ORDER BY total_revenue DESC "
        "LIMIT 50"
    )
    boundary_heavy_sql = heavy_sql.replace("o.amount > 50", "o.amount > 51")

    await _seed_heavy_tables(client, base_url, pool, args.heavy_customers, args.heavy_orders)
    try:
        clr = await client.post(f"{base_url}/cache/clear")
        clr.raise_for_status()

        print("\n=== Heavy Complex Query Correctness Checks ===")
        r_miss = await _post_query(client, base_url, heavy_sql)
        assert r_miss["source"] == "database_live"
        if pool is not None:
            direct_rows = await _direct_mysql_query(pool, heavy_sql)
            assert _rows_equal(r_miss["data"], direct_rows), "Heavy query output differed from direct MySQL"
        print(f"[PASS] Heavy JOIN/GROUP BY live miss matched MySQL (rows={r_miss['row_count']})")

        # L2 paraphrased check (swapped JOIN ON + swapped WHERE AND + alias syntax)
        t0 = time.perf_counter()
        r_para = await _post_query(client, base_url, paraphrased_heavy_sql)
        para_ms = (time.perf_counter() - t0) * 1000.0
        assert _rows_equal(r_para["data"], r_miss["data"]), "Paraphrased heavy query mismatched live data"
        print(
            f"[PASS] Paraphrased JOIN/AND query accurate (source={r_para['source']}, "
            f"similarity={r_para.get('similarity')}, {para_ms:.2f} ms)"
        )

        # Boundary shift check inside heavy JOIN query
        r_bound = await _post_query(client, base_url, boundary_heavy_sql)
        assert r_bound["source"] == "database_live", "Guardrail failed to block o.amount > 51 vs > 50"
        print("[PASS] Guardrail blocked boundary shift (o.amount > 51 vs > 50) on heavy JOIN query")

        stats_list = await run_latency_benchmarks(
            client, base_url, pool, args.iterations, bench_sql=heavy_sql
        )
        print_benchmark_table(
            stats_list,
            title=f"Heavy Benchmark ({args.heavy_orders:,} orders JOIN {args.heavy_customers:,} customers)",
        )
    finally:
        if not args.keep_table:
            await _post_query(client, base_url, "DROP TABLE IF EXISTS semquery_bench_orders")
            await _post_query(client, base_url, "DROP TABLE IF EXISTS semquery_bench_customers")


async def main_async(args: argparse.Namespace) -> None:
    base_url = args.base_url.rstrip("/")

    pool: aiomysql.Pool | None = None
    if not args.skip_direct_mysql:
        db_url = os.getenv("DATABASE_URL") or "mysql://root:password@localhost:3306/semquery_test"
        db_cfg = parse_database_url(db_url)
        pool = await aiomysql.create_pool(
            host=db_cfg["host"],
            port=db_cfg["port"],
            user=db_cfg["user"],
            password=db_cfg["password"],
            db=db_cfg["db"],
            minsize=1,
            maxsize=5,
            autocommit=True,
            cursorclass=aiomysql.DictCursor,
        )

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            health = await client.get(f"{base_url}/health")
            health.raise_for_status()
            health_json = health.json()
            print("Health check:", health_json)
            if health_json.get("mysql") != "connected":
                raise RuntimeError(f"MySQL is not connected on server: {health_json}")

            if args.heavy:
                await run_heavy_suite(client, base_url, pool, args)
            else:
                await _seed_benchmark_table(client, base_url)
                try:
                    await run_correctness_tests(client, base_url, pool)
                    stats_list = await run_latency_benchmarks(client, base_url, pool, args.iterations)
                    print_benchmark_table(stats_list)
                finally:
                    if not args.keep_table:
                        await _post_query(client, base_url, "DROP TABLE IF EXISTS semquery_bench_users")
    finally:
        if pool is not None:
            pool.close()
            await pool.wait_closed()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SemQuery correctness & performance benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="SemQuery FastAPI URL")
    parser.add_argument("--iterations", type=int, default=100, help="Benchmark iterations per path")
    parser.add_argument(
        "--heavy",
        action="store_true",
        help="Run complex JOIN + GROUP BY benchmark over large tables (100k orders x 10k customers)",
    )
    parser.add_argument("--heavy-customers", type=int, default=10000, help="Customer rows for --heavy")
    parser.add_argument("--heavy-orders", type=int, default=100000, help="Order rows for --heavy")
    parser.add_argument(
        "--skip-direct-mysql",
        action="store_true",
        help="Skip direct aiomysql baseline queries",
    )
    parser.add_argument(
        "--keep-table",
        action="store_true",
        help="Keep benchmark table(s) after benchmark finishes",
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
