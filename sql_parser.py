"""Phase 1: SQL parsing, classification, extraction, and normalization for SemQuery."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Literal

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


QueryType = Literal["read", "write", "ddl", "other"]

_READ_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.SetOperation,
    exp.Subquery,
)

_WRITE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Merge", None),
    )
    if t is not None
)

_DDL_TYPES: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (
        getattr(exp, "Create", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Drop", None),
        getattr(exp, "TruncateTable", None),
    )
    if t is not None
)

_WRITE_KEYWORDS = {"INSERT", "UPDATE", "DELETE", "REPLACE", "MERGE"}
_DDL_KEYWORDS = {"CREATE", "ALTER", "DROP", "TRUNCATE", "RENAME"}
_READ_KEYWORDS = {"SELECT", "WITH"}

# Strict SQL reserved words that should remain quoted if originally quoted.
_RESERVED_IDENTIFIERS = {
    "select", "from", "where", "order", "group", "by", "having", "limit",
    "offset", "join", "inner", "left", "right", "outer", "on", "as", "and",
    "or", "not", "in", "is", "null", "true", "false", "insert", "into",
    "values", "update", "set", "delete", "create", "alter", "drop", "table",
    "index", "key", "primary", "default", "desc", "asc", "distinct",
    "union", "all", "case", "when", "then", "else", "end", "exists", "like",
    "between",
}

_SIMPLE_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


class SQLParseError(Exception):
    """Raised when an incoming SQL string is empty, malformed, or unsupported."""


@dataclass
class ParsedQuery:
    """Structured representation of a parsed and normalized SQL statement."""

    raw_sql: str
    normalized_sql: str
    query_type: QueryType
    tables: list[str]
    where_clauses: list[exp.Where]
    ast: exp.Expression
    dialect: str = "mysql"
    where_sqls: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.where_sqls = [w.sql(dialect=self.dialect) for w in self.where_clauses]


def _classify_statement(ast: exp.Expression, raw_sql: str) -> QueryType:
    """Classify a parsed sqlglot AST node into read, write, ddl, or other."""
    if isinstance(ast, _READ_TYPES):
        return "read"
    if _WRITE_TYPES and isinstance(ast, _WRITE_TYPES):
        return "write"
    if _DDL_TYPES and isinstance(ast, _DDL_TYPES):
        return "ddl"

    # Handle statements that sqlglot parses as generic Command nodes (e.g., TRUNCATE / REPLACE).
    if isinstance(ast, exp.Command):
        cmd_name = (ast.name or "").strip().upper()
        if not cmd_name:
            tokens = raw_sql.strip().split(maxsplit=1)
            cmd_name = tokens[0].upper() if tokens else ""
        if cmd_name in _WRITE_KEYWORDS:
            return "write"
        if cmd_name in _DDL_KEYWORDS:
            return "ddl"
        if cmd_name in _READ_KEYWORDS:
            return "read"

    return "other"


def _normalize_ast(ast: exp.Expression) -> exp.Expression:
    """Return a normalized copy of the AST with comments stripped and identifiers lowercased."""
    normalized = ast.copy()

    for node in normalized.walk():
        node.comments = None
        if isinstance(node, exp.Identifier) and node.name:
            lowered = node.name.lower()
            node.set("this", lowered)
            if (
                node.quoted
                and _SIMPLE_IDENTIFIER_RE.fullmatch(lowered)
                and lowered not in _RESERVED_IDENTIFIERS
            ):
                node.set("quoted", False)

    return normalized


def _extract_tables(ast: exp.Expression, raw_sql: str) -> list[str]:
    """Extract sorted, unique lowercase table names referenced by the statement."""
    cte_names = {
        cte.alias_or_name.lower()
        for cte in ast.find_all(exp.CTE)
        if cte.alias_or_name
    }

    tables: set[str] = set()
    for table in ast.find_all(exp.Table):
        name = table.name.strip().lower()
        if not name:
            continue
        # Skip unqualified references to CTE aliases defined within the same query.
        if name in cte_names and not table.db:
            continue
        tables.add(name)

    # Fallback for generic Command statements where sqlglot doesn't emit exp.Table nodes.
    if not tables and isinstance(ast, exp.Command):
        match = re.match(
            r"^\s*(?:TRUNCATE(?:\s+TABLE)?|DROP\s+TABLE(?:\s+IF\s+EXISTS)?|"
            r"ALTER\s+TABLE|CREATE\s+TABLE(?:\s+IF\s+NOT\s+EXISTS)?|"
            r"REPLACE\s+INTO)\s+[`\"]?(?:[a-zA-Z0-9_]+\.)?([a-zA-Z0-9_]+)[`\"]?",
            raw_sql,
            flags=re.IGNORECASE,
        )
        if match:
            tables.add(match.group(1).lower())

    return sorted(tables)


def parse_and_normalize_sql(sql: str, dialect: str = "mysql") -> ParsedQuery:
    """Parse, classify, normalize, and extract metadata from a single SQL statement."""
    if not isinstance(sql, str) or not sql.strip():
        raise SQLParseError("SQL query must be a non-empty string.")

    try:
        parsed_statements = sqlglot.parse(sql, read=dialect)
    except ParseError as exc:
        raise SQLParseError(f"Failed to parse SQL: {exc}") from exc

    statements = [stmt for stmt in parsed_statements if stmt is not None]
    if not statements:
        raise SQLParseError("No executable SQL statement found.")
    if len(statements) > 1:
        raise SQLParseError("Multiple SQL statements are not supported in a single query.")

    raw_ast = statements[0]
    query_type = _classify_statement(raw_ast, sql)
    normalized_ast = _normalize_ast(raw_ast)
    normalized_sql = normalized_ast.sql(dialect=dialect, comments=False)
    tables = _extract_tables(normalized_ast, sql)
    where_clauses = list(normalized_ast.find_all(exp.Where))

    return ParsedQuery(
        raw_sql=sql,
        normalized_sql=normalized_sql,
        query_type=query_type,
        tables=tables,
        where_clauses=where_clauses,
        ast=normalized_ast,
        dialect=dialect,
    )


if __name__ == "__main__":
    sample_queries = [
        "select Name, AGE from Users where age > 30 -- fetch adult users",
        "SELECT `name`, `age` FROM `users` WHERE age > 30;",
        "SELECT name, age FROM users WHERE city = 'New York' AND age > 30",
        "WITH recent AS (SELECT id, user_id FROM Orders WHERE total > 100) SELECT u.name, r.total FROM Users AS u JOIN recent r ON u.id = r.user_id",
        "INSERT INTO Users (name, age) VALUES ('Alice', 28)",
        "UPDATE Users SET age = 29 WHERE name = 'Alice'",
        "DELETE FROM Orders WHERE id = 10",
        "REPLACE INTO Users (id, name) VALUES (1, 'Bob')",
        "ALTER TABLE Users ADD COLUMN email VARCHAR(255)",
        "DROP TABLE IF EXISTS TempUsers",
        "TRUNCATE TABLE Users",
        "SHOW TABLES",
    ]

    for idx, q in enumerate(sample_queries, start=1):
        parsed = parse_and_normalize_sql(q)
        print(f"[{idx}] type={parsed.query_type} | tables={parsed.tables}")
        print(f"    normalized: {parsed.normalized_sql}")
        print(f"    where:      {parsed.where_sqls}")

    # Verify equivalent formatting variants produce identical normalized SQL.
    q_a = parse_and_normalize_sql("select `Name`, `Age` from `Users` where age > 30")
    q_b = parse_and_normalize_sql("SELECT name, age FROM users WHERE age > 30 -- comment")
    assert q_a.normalized_sql == q_b.normalized_sql, (
        f"Mismatch: {q_a.normalized_sql!r} != {q_b.normalized_sql!r}"
    )
    print("\nNormalization equivalence assertion passed!")

    # Verify error handling on empty / multi-statement / invalid SQL.
    for bad_sql in ["", "   ", "SELECT 1; DROP TABLE users;", "SELECT * FROM (SELECT 1"]:
        try:
            parse_and_normalize_sql(bad_sql)
            raise AssertionError(f"Expected SQLParseError for: {bad_sql!r}")
        except SQLParseError as err:
            print(f"Caught expected SQLParseError for {bad_sql!r}: {err}")
