"""Comprehensive unit tests for Phase 4 (guardrails.py)."""

import unittest

from guardrails import evaluate_guardrails
from sql_parser import parse_and_normalize_sql


class TestGuardrails(unittest.TestCase):
    """Test AST structural, projection, join, and predicate guardrails."""

    def test_allows_equivalent_aliases_and_reordered_predicates(self) -> None:
        self.assertTrue(
            evaluate_guardrails(
                "SELECT u.id, u.name FROM users AS u WHERE u.age > 30 AND u.status = 'active'",
                "SELECT id, name FROM users WHERE status = 'active' AND age > 30",
            ).allowed
        )
        # Flipped literal-on-left comparison & IN list order
        self.assertTrue(
            evaluate_guardrails(
                "SELECT name FROM users WHERE 30 < age AND role IN ('user', 'admin')",
                "SELECT name FROM users WHERE age > 30 AND role IN ('admin', 'user')",
            ).allowed
        )

    def test_allows_parsed_query_inputs(self) -> None:
        inc = parse_and_normalize_sql("SELECT id, name FROM users WHERE age > 30")
        cand = parse_and_normalize_sql("SELECT u.id, u.name FROM users u WHERE u.age > 30")
        res = evaluate_guardrails(inc, cand)
        self.assertTrue(res.allowed, res.reason)

    def test_allows_joins_with_different_aliases_and_flipped_on(self) -> None:
        inc = (
            "SELECT usr.name, ord.total FROM users usr "
            "INNER JOIN orders ord ON ord.user_id = usr.id WHERE ord.total > 100"
        )
        cand = (
            "SELECT u.name, o.total FROM users AS u "
            "INNER JOIN orders AS o ON u.id = o.user_id WHERE o.total > 100"
        )
        res = evaluate_guardrails(inc, cand)
        self.assertTrue(res.allowed, res.reason)

    def test_rejects_boundary_and_literal_shifts(self) -> None:
        reject_pairs = [
            ("SELECT name FROM users WHERE age > 31", "SELECT name FROM users WHERE age > 30"),
            ("SELECT name FROM users WHERE age >= 30", "SELECT name FROM users WHERE age > 30"),
            ("SELECT name FROM users WHERE status = 'pending'", "SELECT name FROM users WHERE status = 'active'"),
            ("SELECT name FROM users WHERE status = 'Active'", "SELECT name FROM users WHERE status = 'active'"),
            ("SELECT name FROM users WHERE age > 30", "SELECT name FROM users"),
            ("SELECT name FROM users WHERE age > 30 AND active = 1", "SELECT name FROM users WHERE age > 30"),
        ]
        for inc, cand in reject_pairs:
            with self.subTest(inc=inc, cand=cand):
                res = evaluate_guardrails(inc, cand)
                self.assertFalse(res.allowed, f"Expected reject for {inc} vs {cand}")

    def test_projection_coverage_and_rejections(self) -> None:
        # Subset of cached columns -> allowed
        self.assertTrue(
            evaluate_guardrails(
                "SELECT id, name FROM users WHERE age > 30",
                "SELECT id, name, email FROM users WHERE age > 30",
            ).allowed
        )
        # Candidate SELECT * covers plain column subset -> allowed
        self.assertTrue(
            evaluate_guardrails(
                "SELECT id, name FROM users WHERE age > 30",
                "SELECT * FROM users WHERE age > 30",
            ).allowed
        )
        # Incoming asks for extra column not in cache -> rejected
        self.assertFalse(
            evaluate_guardrails(
                "SELECT id, name, email FROM users WHERE age > 30",
                "SELECT id, name FROM users WHERE age > 30",
            ).allowed
        )
        # Incoming asks for SELECT * when cache only has subset -> rejected
        self.assertFalse(
            evaluate_guardrails(
                "SELECT * FROM users WHERE age > 30",
                "SELECT id, name FROM users WHERE age > 30",
            ).allowed
        )
        # Output alias mismatch -> rejected
        self.assertFalse(
            evaluate_guardrails(
                "SELECT id, name AS user_name FROM users",
                "SELECT id, name FROM users",
            ).allowed
        )

    def test_rejects_table_join_modifier_and_type_mismatches(self) -> None:
        reject_pairs = [
            ("SELECT id FROM admins", "SELECT id FROM users"),
            (
                "SELECT u.id FROM users u LEFT JOIN orders o ON u.id = o.user_id",
                "SELECT u.id FROM users u INNER JOIN orders o ON u.id = o.user_id",
            ),
            (
                "SELECT DISTINCT name FROM users",
                "SELECT name FROM users",
            ),
            (
                "SELECT id FROM users ORDER BY age DESC LIMIT 10",
                "SELECT id FROM users ORDER BY age DESC LIMIT 20",
            ),
            (
                "SELECT department, COUNT(*) AS cnt FROM employees GROUP BY department HAVING COUNT(*) > 5",
                "SELECT department, COUNT(*) AS cnt FROM employees GROUP BY department HAVING COUNT(*) > 6",
            ),
            (
                "SELECT id FROM a UNION ALL SELECT id FROM b",
                "SELECT id FROM a UNION SELECT id FROM b",
            ),
            (
                "UPDATE users SET age = 31 WHERE id = 1",
                "SELECT * FROM users WHERE id = 1",
            ),
            (
                "SELECT * FROM (",
                "SELECT * FROM users",
            ),
        ]
        for inc, cand in reject_pairs:
            with self.subTest(inc=inc, cand=cand):
                res = evaluate_guardrails(inc, cand)
                self.assertFalse(res.allowed, f"Expected reject for {inc} vs {cand}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
