"""Phase 6: FastAPI proxy gateway and async MySQL integration for SemQuery."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import date, datetime, time as dt_time
from decimal import Decimal
import hashlib
import os
from typing import Any
from urllib.parse import unquote, urlparse

import aiomysql
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlglot import exp

from guardrails import evaluate_guardrails
from invalidation import invalidate_for_parsed_query
from payload_store import PayloadStore
from sql_parser import ParsedQuery, SQLParseError, parse_and_normalize_sql
from vector_cache import VectorCache

load_dotenv()


class QueryRequest(BaseModel):
    """Incoming SQL query payload for POST /query."""

    sql: str = Field(..., min_length=1, description="SQL statement to execute.")


def parse_database_url(database_url: str) -> dict[str, Any]:
    """Parse a mysql://user:password@host:port/db URL into aiomysql kwargs."""
    parsed = urlparse(database_url)
    if not parsed.scheme or not parsed.scheme.startswith("mysql"):
        raise ValueError(f"Unsupported DATABASE_URL scheme: {parsed.scheme!r}")

    db_name = parsed.path.lstrip("/")
    if not db_name:
        raise ValueError("DATABASE_URL must specify a database name.")

    return {
        "host": parsed.hostname or "localhost",
        "port": parsed.port or 3306,
        "user": unquote(parsed.username) if parsed.username else "root",
        "password": unquote(parsed.password) if parsed.password else "",
        "db": db_name,
    }


def _make_cache_id(normalized_sql: str) -> str:
    return hashlib.sha256(normalized_sql.encode("utf-8")).hexdigest()[:24]


def _serialize_value(val: Any) -> Any:
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, (datetime, date, dt_time)):
        return val.isoformat()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return val


def _serialize_rows(rows: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    return [{k: _serialize_value(v) for k, v in dict(row).items()} for row in rows]


def _project_rows_for_query(
    parsed: ParsedQuery,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Trim extra cached columns when incoming query selects an explicit column subset."""
    if not rows or not isinstance(parsed.ast, exp.Select):
        return rows

    exprs = parsed.ast.expressions or []
    if any(isinstance(e, exp.Star) for e in exprs):
        return rows

    requested_names: list[str] = []
    for expr in exprs:
        if isinstance(expr, exp.Alias):
            requested_names.append(expr.alias.lower())
        elif isinstance(expr, exp.Column):
            requested_names.append(expr.name.lower())
        else:
            return rows

    if not requested_names:
        return rows

    # Build case-insensitive key map per row; if any requested key is missing, return rows intact.
    projected: list[dict[str, Any]] = []
    for row in rows:
        lower_to_actual = {k.lower(): k for k in row.keys()}
        if not all(req in lower_to_actual for req in requested_names):
            return rows
        projected.append({req: row[lower_to_actual[req]] for req in requested_names})
    return projected


async def _execute_mysql_read(pool: Any, sql: str) -> list[dict[str, Any]]:
    async with pool.acquire() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql)
            rows = await cur.fetchall()
            return _serialize_rows(rows or [])


async def _execute_mysql_write(pool: Any, sql: str) -> int:
    async with pool.acquire() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql)
            return int(cur.rowcount or 0)


async def _execute_mysql_other(pool: Any, sql: str) -> tuple[list[dict[str, Any]] | None, int]:
    async with pool.acquire() as conn:
        async with conn.cursor() as cur:
            await cur.execute(sql)
            if getattr(cur, "description", None) is not None:
                rows = await cur.fetchall()
                return _serialize_rows(rows or []), int(cur.rowcount or 0)
            return None, int(cur.rowcount or 0)


def create_app(
    payload_store: PayloadStore | None = None,
    vector_cache: VectorCache | None = None,
    mysql_pool: Any | None = None,
) -> FastAPI:
    """Create and configure the SemQuery FastAPI application."""
    owns_pool = mysql_pool is None

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        load_dotenv()

        app_instance.state.payload_store = payload_store or PayloadStore()
        app_instance.state.vector_cache = vector_cache or VectorCache()

        if mysql_pool is not None:
            app_instance.state.mysql_pool = mysql_pool
        else:
            db_url = os.getenv("DATABASE_URL") or "mysql://root:password@localhost:3306/semquery_test"
            db_cfg = parse_database_url(db_url)
            app_instance.state.mysql_pool = await aiomysql.create_pool(
                host=db_cfg["host"],
                port=db_cfg["port"],
                user=db_cfg["user"],
                password=db_cfg["password"],
                db=db_cfg["db"],
                minsize=1,
                maxsize=10,
                autocommit=True,
                cursorclass=aiomysql.DictCursor,
            )

        try:
            yield
        finally:
            if owns_pool and getattr(app_instance.state, "mysql_pool", None) is not None:
                app_instance.state.mysql_pool.close()
                await app_instance.state.mysql_pool.wait_closed()

    app = FastAPI(
        title="SemQuery",
        description="Semantic SQL Query Optimizer & Caching Middleware Proxy",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        store: PayloadStore = app.state.payload_store
        vcache: VectorCache = app.state.vector_cache
        pool = app.state.mysql_pool

        mysql_status = "connected"
        overall_status = "ok"
        try:
            await _execute_mysql_read(pool, "SELECT 1 AS ok")
        except Exception as exc:
            mysql_status = f"error: {exc}"
            overall_status = "degraded"

        return {
            "status": overall_status,
            "mysql": mysql_status,
            "sqlite_cache": await asyncio.to_thread(store.get_stats),
            "vector_cache": await asyncio.to_thread(vcache.get_stats),
        }

    @app.post("/cache/clear")
    async def clear_cache() -> dict[str, Any]:
        store: PayloadStore = app.state.payload_store
        vcache: VectorCache = app.state.vector_cache

        sqlite_cleared = await asyncio.to_thread(store.clear)
        vector_cleared = await asyncio.to_thread(vcache.clear)
        return {
            "status": "cleared",
            "sqlite_deleted": sqlite_cleared,
            "vector_deleted": vector_cleared,
        }

    @app.post("/query")
    async def run_query(request: QueryRequest) -> dict[str, Any]:
        try:
            parsed = parse_and_normalize_sql(request.sql)
        except SQLParseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        store: PayloadStore = app.state.payload_store
        vcache: VectorCache = app.state.vector_cache
        pool = app.state.mysql_pool

        if parsed.query_type in ("write", "ddl"):
            try:
                rows_affected = await _execute_mysql_write(pool, request.sql)
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Database execution failed: {exc}",
                ) from exc

            inv_result = await asyncio.to_thread(
                invalidate_for_parsed_query, parsed, store, vcache
            )
            return {
                "source": "database_live",
                "query_type": parsed.query_type,
                "normalized_sql": parsed.normalized_sql,
                "rows_affected": rows_affected,
                "invalidated_cache_ids": inv_result.invalidated_cache_ids,
                "affected_tables": inv_result.affected_tables,
            }

        if parsed.query_type == "other":
            try:
                rows, rows_affected = await _execute_mysql_other(pool, request.sql)
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Database execution failed: {exc}",
                ) from exc

            resp: dict[str, Any] = {
                "source": "database_live",
                "query_type": parsed.query_type,
                "normalized_sql": parsed.normalized_sql,
            }
            if rows is not None:
                resp["data"] = rows
                resp["row_count"] = len(rows)
            else:
                resp["rows_affected"] = rows_affected
            return resp

        # query_type == "read":
        # L1 fast-path: exact normalized SQL lookup in SQLite (skips embedding inference)
        exact_cache_id = _make_cache_id(parsed.normalized_sql)
        exact_rows = await asyncio.to_thread(
            store.get_exact_payload, exact_cache_id, parsed.normalized_sql
        )
        if exact_rows is not None:
            return {
                "source": "semantic_cache",
                "cache_id": exact_cache_id,
                "similarity": 1.0,
                "normalized_sql": parsed.normalized_sql,
                "data": exact_rows,
                "row_count": len(exact_rows),
            }

        # L2 semantic path: search ChromaDB candidates -> verify SQLite + AST guardrails
        candidates = await asyncio.to_thread(vcache.search_similar, parsed.normalized_sql, 5)
        for cand in candidates:
            cached_rows = await asyncio.to_thread(store.get_payload, cand.cache_id)
            if cached_rows is None:
                # Expired or missing in SQLite; keep ChromaDB in sync.
                await asyncio.to_thread(vcache.delete_entries, [cand.cache_id])
                continue

            guardrail = evaluate_guardrails(parsed, cand.normalized_sql)
            if not guardrail.allowed:
                continue

            final_rows = _project_rows_for_query(parsed, cached_rows)
            return {
                "source": "semantic_cache",
                "cache_id": cand.cache_id,
                "similarity": round(cand.similarity, 6),
                "normalized_sql": parsed.normalized_sql,
                "data": final_rows,
                "row_count": len(final_rows),
            }

        # Cache miss: execute against live MySQL and store eligible result sets.
        try:
            rows = await _execute_mysql_read(pool, request.sql)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Database execution failed: {exc}",
            ) from exc

        cache_id = _make_cache_id(parsed.normalized_sql)
        put_res = await asyncio.to_thread(
            store.put_payload,
            cache_id,
            parsed.normalized_sql,
            rows,
            parsed.tables,
        )
        if put_res.evicted_cache_ids:
            await asyncio.to_thread(vcache.delete_entries, put_res.evicted_cache_ids)
        if put_res.stored:
            await asyncio.to_thread(
                vcache.add_entry,
                cache_id,
                parsed.normalized_sql,
                {"tables": parsed.tables},
            )

        return {
            "source": "database_live",
            "cache_id": cache_id if put_res.stored else None,
            "cached": put_res.stored,
            "normalized_sql": parsed.normalized_sql,
            "data": rows,
            "row_count": len(rows),
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
