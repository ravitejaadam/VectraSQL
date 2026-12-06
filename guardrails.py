"""Phase 4: AST guardrails and predicate safety checks for semantic cache hits."""

from __future__ import annotations

from dataclasses import dataclass

from sqlglot import exp

from sql_parser import ParsedQuery, SQLParseError, parse_and_normalize_sql


@dataclass(frozen=True)
class GuardrailResult:
    """Decision returned by AST guardrail verification."""

    allowed: bool
    reason: str


def _ensure_parsed(query: str | ParsedQuery, dialect: str) -> ParsedQuery:
    if isinstance(query, ParsedQuery):
        return query
    return parse_and_normalize_sql(query, dialect=dialect)


def _strip_parens(node: exp.Expression) -> exp.Expression:
    current = node
    while isinstance(current, exp.Paren):
        current = current.this
    return current


def _build_table_alias_map(select_ast: exp.Select) -> tuple[dict[str, str], bool]:
    """Map alias/table qualifiers to canonical table names when safe (no repeated tables)."""
    table_nodes: list[exp.Table] = []

    from_clause = select_ast.args.get("from_")
    if from_clause is not None and isinstance(from_clause.this, exp.Table):
        table_nodes.append(from_clause.this)

    for join in select_ast.args.get("joins") or []:
        if isinstance(join.this, exp.Table):
            table_nodes.append(join.this)

    # Check if any physical table appears more than once (e.g., self-join).
    table_names = [t.name.lower() for t in table_nodes if t.name]
    has_repeated_table = len(table_names) != len(set(table_names))
    if has_repeated_table or not table_nodes:
        return {}, len(table_nodes) == 1 and not has_repeated_table

    alias_map: dict[str, str] = {}
    is_single_table = len(table_nodes) == 1
    for tbl in table_nodes:
        tname = tbl.name.lower()
        alias = tbl.alias.lower() if tbl.alias else ""
        alias_map[tname] = "" if is_single_table else tname
        if alias:
            alias_map[alias] = "" if is_single_table else tname

    return alias_map, is_single_table


def _canonicalize_boolean_expr(node: exp.Expression, dialect: str) -> exp.Expression:
    """Recursively canonicalize commutative boolean/comparison operators in a cloned AST."""
    node = _strip_parens(node)

    if isinstance(node, (exp.And, exp.Or)):
        op_cls = type(node)
        items: list[exp.Expression] = []

        def _collect(expr: exp.Expression) -> None:
            unwrapped = _strip_parens(expr)
            if isinstance(unwrapped, op_cls):
                _collect(unwrapped.left)
                _collect(unwrapped.right)
            else:
                items.append(_canonicalize_boolean_expr(unwrapped, dialect))

        _collect(node)
        items.sort(key=lambda e: e.sql(dialect=dialect))

        result = items[0]
        for nxt in items[1:]:
            result = op_cls(this=result, expression=nxt)
        return result

    # Normalize children first
    for key, val in list(node.args.items()):
        if isinstance(val, exp.Expression):
            node.set(key, _canonicalize_boolean_expr(val, dialect))
        elif isinstance(val, list):
            node.set(
                key,
                [
                    _canonicalize_boolean_expr(item, dialect)
                    if isinstance(item, exp.Expression)
                    else item
                    for item in val
                ],
            )

    # Sort commutative equality / inequality operands (e.g., 1 = id -> id = 1)
    if isinstance(node, (exp.EQ, exp.NEQ)):
        left_sql = node.left.sql(dialect=dialect)
        right_sql = node.right.sql(dialect=dialect)
        if right_sql < left_sql:
            return type(node)(this=node.right.copy(), expression=node.left.copy())

    # Flip literal-on-left inequalities (e.g., 30 < age -> age > 30)
    flip_map = {
        exp.LT: exp.GT,
        exp.LTE: exp.GTE,
        exp.GT: exp.LT,
        exp.GTE: exp.LTE,
    }
    if type(node) in flip_map and isinstance(node.left, exp.Literal) and not isinstance(node.right, exp.Literal):
        return flip_map[type(node)](this=node.right.copy(), expression=node.left.copy())

    # Sort IN (...) literal lists for order-independent comparison
    if isinstance(node, exp.In) and node.expressions:
        sorted_exprs = sorted(node.expressions, key=lambda e: e.sql(dialect=dialect))
        node.set("expressions", sorted_exprs)

    return node


def _canonicalize_select(select_ast: exp.Select, dialect: str) -> exp.Select:
    """Return a canonicalized copy of a Select AST with safe alias normalization."""
    cloned = select_ast.copy()

    # Recursively canonicalize any nested subqueries inside this SELECT first.
    for sub_select in list(cloned.find_all(exp.Select)):
        if sub_select is not cloned:
            canon_sub = _canonicalize_select(sub_select, dialect)
            sub_select.replace(canon_sub)

    alias_map, is_single_table = _build_table_alias_map(cloned)

    if alias_map:
        # Remove table aliases on FROM / JOIN tables when unambiguous.
        from_clause = cloned.args.get("from_")
        if from_clause is not None and isinstance(from_clause.this, exp.Table):
            from_clause.this.set("alias", None)
        for join in cloned.args.get("joins") or []:
            if isinstance(join.this, exp.Table):
                join.this.set("alias", None)

        # Rewrite column table qualifiers (e.g., u.name -> name or users.name).
        for col in cloned.find_all(exp.Column):
            if col.table:
                tbl_key = col.table.lower()
                if tbl_key in alias_map:
                    mapped = alias_map[tbl_key]
                    if is_single_table or mapped == "":
                        col.set("table", None)
                    else:
                        col.set("table", exp.to_identifier(mapped))
            elif is_single_table:
                col.set("table", None)

    for join in cloned.args.get("joins") or []:
        on_expr = join.args.get("on")
        if on_expr is not None:
            join.set("on", _canonicalize_boolean_expr(on_expr, dialect))

    where = cloned.args.get("where")
    if where is not None and where.this is not None:
        where.set("this", _canonicalize_boolean_expr(where.this, dialect))

    having = cloned.args.get("having")
    if having is not None and having.this is not None:
        having.set("this", _canonicalize_boolean_expr(having.this, dialect))

    return cloned


def _projection_key(expr: exp.Expression, dialect: str) -> tuple[str, str]:
    """Return (underlying_expression_sql, output_column_name) for a SELECT item."""
    if isinstance(expr, exp.Alias):
        inner = expr.this
        out_name = expr.alias.lower()
    else:
        inner = expr
        if isinstance(expr, exp.Column):
            out_name = expr.name.lower()
        else:
            out_name = expr.sql(dialect=dialect)
    return inner.sql(dialect=dialect), out_name


def _check_projections(inc: exp.Select, cand: exp.Select, dialect: str) -> GuardrailResult:
    """Verify candidate SELECT list covers every column/expression requested by incoming."""
    inc_exprs = inc.expressions or []
    cand_exprs = cand.expressions or []

    cand_has_star = any(isinstance(e, exp.Star) for e in cand_exprs)
    inc_has_star = any(isinstance(e, exp.Star) for e in inc_exprs)

    if inc_has_star and not cand_has_star:
        return GuardrailResult(
            allowed=False,
            reason="Incoming query requests SELECT * but candidate only cached specific columns.",
        )

    if cand_has_star and inc_has_star:
        return GuardrailResult(allowed=True, reason="Both queries select *.")

    # If candidate selected *, allow incoming plain column subsets on non-grouped single-table reads.
    if cand_has_star:
        has_joins = bool(cand.args.get("joins"))
        has_group = bool(cand.args.get("group"))
        if not has_joins and not has_group and all(isinstance(e, exp.Column) for e in inc_exprs):
            return GuardrailResult(allowed=True, reason="Candidate SELECT * covers requested columns.")
        return GuardrailResult(
            allowed=False,
            reason="Candidate SELECT * cannot safely satisfy complex or joined projection.",
        )

    cand_keys = {_projection_key(e, dialect) for e in cand_exprs}
    for expr in inc_exprs:
        key = _projection_key(expr, dialect)
        if key not in cand_keys:
            return GuardrailResult(
                allowed=False,
                reason=f"Requested projection '{expr.sql(dialect=dialect)}' is missing from cached query.",
            )

    return GuardrailResult(allowed=True, reason="All requested projections are covered.")


def _clause_sql(node: exp.Expression | None, dialect: str) -> str:
    return node.sql(dialect=dialect) if node is not None else ""


def _check_select_pair(inc: exp.Select, cand: exp.Select, dialect: str) -> GuardrailResult:
    """Run structural, projection, and predicate checks on two canonicalized Select ASTs."""
    # 1. CTEs (WITH clauses)
    if _clause_sql(inc.args.get("with_"), dialect) != _clause_sql(cand.args.get("with_"), dialect):
        return GuardrailResult(allowed=False, reason="CTE (WITH clause) mismatch.")

    # 2. FROM & JOIN structure
    if _clause_sql(inc.args.get("from_"), dialect) != _clause_sql(cand.args.get("from_"), dialect):
        return GuardrailResult(allowed=False, reason="FROM clause mismatch.")

    inc_joins = [_clause_sql(j, dialect) for j in (inc.args.get("joins") or [])]
    cand_joins = [_clause_sql(j, dialect) for j in (cand.args.get("joins") or [])]
    if inc_joins != cand_joins:
        return GuardrailResult(allowed=False, reason="JOIN structure or join condition mismatch.")

    # 3. DISTINCT modifier
    if _clause_sql(inc.args.get("distinct"), dialect) != _clause_sql(cand.args.get("distinct"), dialect):
        return GuardrailResult(allowed=False, reason="DISTINCT modifier mismatch.")

    # 4. WHERE predicates (must be semantically identical after canonicalization)
    inc_where = _clause_sql(inc.args.get("where"), dialect)
    cand_where = _clause_sql(cand.args.get("where"), dialect)
    if inc_where != cand_where:
        return GuardrailResult(
            allowed=False,
            reason=f"WHERE predicate mismatch: incoming ({inc_where or 'none'}) != cached ({cand_where or 'none'}).",
        )

    # 5. GROUP BY, HAVING, ORDER BY, LIMIT, OFFSET
    for clause_name in ("group", "having", "order", "limit", "offset"):
        if _clause_sql(inc.args.get(clause_name), dialect) != _clause_sql(cand.args.get(clause_name), dialect):
            return GuardrailResult(
                allowed=False,
                reason=f"{clause_name.upper()} clause mismatch.",
            )

    # 6. SELECT projections
    return _check_projections(inc, cand, dialect)


def _check_ast_pair(inc_ast: exp.Expression, cand_ast: exp.Expression, dialect: str) -> GuardrailResult:
    """Verify two read ASTs are safe to treat as a semantic cache hit."""
    if type(inc_ast) is not type(cand_ast):
        return GuardrailResult(
            allowed=False,
            reason=f"AST root mismatch: {type(inc_ast).__name__} != {type(cand_ast).__name__}.",
        )

    if isinstance(inc_ast, exp.Select) and isinstance(cand_ast, exp.Select):
        canon_inc = _canonicalize_select(inc_ast, dialect)
        canon_cand = _canonicalize_select(cand_ast, dialect)
        return _check_select_pair(canon_inc, canon_cand, dialect)

    if isinstance(inc_ast, exp.SetOperation) and isinstance(cand_ast, exp.SetOperation):
        if bool(inc_ast.args.get("distinct")) != bool(cand_ast.args.get("distinct")):
            return GuardrailResult(allowed=False, reason="Set operation DISTINCT/ALL mismatch.")
        left_res = _check_ast_pair(inc_ast.left, cand_ast.left, dialect)
        if not left_res.allowed:
            return left_res
        right_res = _check_ast_pair(inc_ast.right, cand_ast.right, dialect)
        if not right_res.allowed:
            return right_res
        for clause_name in ("order", "limit", "offset"):
            if _clause_sql(inc_ast.args.get(clause_name), dialect) != _clause_sql(cand_ast.args.get(clause_name), dialect):
                return GuardrailResult(allowed=False, reason=f"Set operation {clause_name.upper()} mismatch.")
        return GuardrailResult(allowed=True, reason="Set operation branches and modifiers match.")

    # Fallback for other read forms (e.g., parenthesized Subquery): require exact normalized SQL match.
    if inc_ast.sql(dialect=dialect) == cand_ast.sql(dialect=dialect):
        return GuardrailResult(allowed=True, reason="Exact AST SQL match.")
    return GuardrailResult(allowed=False, reason="Complex read AST mismatch.")


def evaluate_guardrails(
    incoming: str | ParsedQuery,
    candidate: str | ParsedQuery,
    dialect: str = "mysql",
) -> GuardrailResult:
    """Evaluate whether a candidate cached query can safely answer an incoming query."""
    try:
        inc_parsed = _ensure_parsed(incoming, dialect)
        cand_parsed = _ensure_parsed(candidate, dialect)
    except SQLParseError as exc:
        return GuardrailResult(allowed=False, reason=f"SQL parse error during guardrail check: {exc}")

    if inc_parsed.query_type != "read" or cand_parsed.query_type != "read":
        return GuardrailResult(
            allowed=False,
            reason=f"Guardrails only allow read queries (got {inc_parsed.query_type!r} vs {cand_parsed.query_type!r}).",
        )

    if set(inc_parsed.tables) != set(cand_parsed.tables):
        return GuardrailResult(
            allowed=False,
            reason=f"Table mismatch: {inc_parsed.tables} != {cand_parsed.tables}.",
        )

    return _check_ast_pair(inc_parsed.ast, cand_parsed.ast, dialect)


if __name__ == "__main__":
    cases = [
        (
            "Alias + formatting variation (SHOULD ALLOW)",
            "SELECT u.id, u.name FROM users AS u WHERE u.age > 30",
            "SELECT id, name FROM users WHERE age > 30",
            True,
        ),
        (
            "Reordered AND predicates (SHOULD ALLOW)",
            "SELECT id, name FROM users WHERE status = 'active' AND age > 30",
            "SELECT id, name FROM users WHERE age > 30 AND status = 'active'",
            True,
        ),
        (
            "Subset of cached columns (SHOULD ALLOW)",
            "SELECT id, name FROM users WHERE age > 30",
            "SELECT id, name, email FROM users WHERE age > 30",
            True,
        ),
        (
            "Filter boundary shift age > 31 vs age > 30 (SHOULD REJECT)",
            "SELECT id, name FROM users WHERE age > 31",
            "SELECT id, name FROM users WHERE age > 30",
            False,
        ),
        (
            "Missing requested column email (SHOULD REJECT)",
            "SELECT id, name, email FROM users WHERE age > 30",
            "SELECT id, name FROM users WHERE age > 30",
            False,
        ),
        (
            "Incoming SELECT * vs partial cache (SHOULD REJECT)",
            "SELECT * FROM users WHERE age > 30",
            "SELECT id, name FROM users WHERE age > 30",
            False,
        ),
        (
            "Different table (SHOULD REJECT)",
            "SELECT id, name FROM admins WHERE age > 30",
            "SELECT id, name FROM users WHERE age > 30",
            False,
        ),
    ]

    for label, inc_sql, cand_sql, expected in cases:
        res = evaluate_guardrails(inc_sql, cand_sql)
        print(f"[{'PASS' if res.allowed == expected else 'FAIL'}] {label}: allowed={res.allowed} ({res.reason})")
        assert res.allowed == expected, f"{label} failed: {res}"

    print("\nPhase 4 self-tests passed!")
