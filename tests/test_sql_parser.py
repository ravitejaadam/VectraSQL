"""Comprehensive unit tests for Phase 1 (sql_parser.py)."""

import unittest

from sql_parser import SQLParseError, parse_and_normalize_sql


class TestSQLParserComplexQueries(unittest.TestCase):
    """Test parsing, classification, normalization, and extraction on complex SQL."""

    def test_multi_table_joins_and_self_join(self) -> None:
        sql = """
        SELECT u.id, u.Name, o.total, p.title
        FROM Users u
        INNER JOIN Orders AS o ON u.id = o.user_id
        LEFT JOIN Order_Items oi ON o.id = oi.order_id
        RIGHT JOIN Products p ON oi.product_id = p.id
        WHERE o.status = 'Completed' AND p.price >= 50
        ORDER BY o.total DESC
        LIMIT 25
        """
        parsed = parse_and_normalize_sql(sql)
        self.assertEqual(parsed.query_type, "read")
        self.assertEqual(parsed.tables, ["order_items", "orders", "products", "users"])
        self.assertEqual(len(parsed.where_clauses), 1)
        self.assertIn("o.status = 'Completed'", parsed.normalized_sql)
        self.assertIn("FROM users AS u", parsed.normalized_sql)

        self_join_sql = """
        SELECT e.name AS employee, m.name AS manager
        FROM Employees e
        LEFT JOIN Employees m ON e.manager_id = m.id
        WHERE e.active = 1
        """
        parsed_self = parse_and_normalize_sql(self_join_sql)
        self.assertEqual(parsed_self.query_type, "read")
        self.assertEqual(parsed_self.tables, ["employees"])

    def test_join_formatting_equivalence(self) -> None:
        q1 = """
        /* monthly report */
        select `u`.`Id`, `u`.`Name`, count(`o`.`id`) as order_count
        from `Users` u
        inner join `Orders` o on `u`.`id` = `o`.`user_id`
        where `u`.`country` = 'India'
        group by `u`.`id`, `u`.`name`
        having count(`o`.`id`) > 2
        """
        q2 = """
        SELECT u.id, u.name, COUNT(o.id) AS order_count
        FROM users AS u
        INNER JOIN orders AS o ON u.id = o.user_id
        WHERE u.country = 'India'
        GROUP BY u.id, u.name
        HAVING COUNT(o.id) > 2
        """
        p1 = parse_and_normalize_sql(q1)
        p2 = parse_and_normalize_sql(q2)
        self.assertEqual(p1.normalized_sql, p2.normalized_sql)
        self.assertEqual(p1.tables, ["orders", "users"])

    def test_aggregates_group_by_having_and_case(self) -> None:
        sql = """
        SELECT
            department,
            COUNT(*) AS headcount,
            COUNT(DISTINCT role) AS unique_roles,
            SUM(salary) AS total_payroll,
            AVG(age) AS avg_age,
            MIN(salary) AS min_sal,
            MAX(salary) AS max_sal,
            SUM(CASE WHEN bonus > 0 THEN 1 ELSE 0 END) AS bonus_recipients
        FROM Employees
        WHERE status IN ('Active', 'Probation') AND hire_date BETWEEN '2020-01-01' AND '2026-12-31'
        GROUP BY department
        HAVING COUNT(*) >= 5 AND AVG(salary) > 50000
        ORDER BY total_payroll DESC
        """
        parsed = parse_and_normalize_sql(sql)
        self.assertEqual(parsed.query_type, "read")
        self.assertEqual(parsed.tables, ["employees"])
        self.assertEqual(len(parsed.where_clauses), 1)
        self.assertIn("'Active'", parsed.normalized_sql)
        self.assertIn("'Probation'", parsed.normalized_sql)
        self.assertIn("HAVING COUNT(*) >= 5", parsed.normalized_sql)

    def test_window_functions_and_nested_subqueries(self) -> None:
        sql = """
        SELECT
            user_id,
            amount,
            ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY created_at DESC) AS rn
        FROM Payments
        WHERE user_id IN (
            SELECT id FROM Users WHERE tier = 'Gold' AND deleted_at IS NULL
        )
        AND EXISTS (
            SELECT 1 FROM Invoices i WHERE i.payment_id = Payments.id
        )
        """
        parsed = parse_and_normalize_sql(sql)
        self.assertEqual(parsed.query_type, "read")
        self.assertEqual(parsed.tables, ["invoices", "payments", "users"])
        self.assertEqual(len(parsed.where_clauses), 3)

    def test_ctes_and_derived_table_joins(self) -> None:
        sql = """
        WITH active_users AS (
            SELECT id, name FROM Users WHERE status = 'Active'
        ),
        top_orders AS (
            SELECT user_id, SUM(total) AS spent FROM Orders GROUP BY user_id
        )
        SELECT au.name, t.spent, p.plan_name
        FROM active_users au
        JOIN top_orders t ON au.id = t.user_id
        LEFT JOIN (
            SELECT user_id, plan_name FROM Subscriptions WHERE active = 1
        ) p ON au.id = p.user_id
        WHERE t.spent > 1000
        """
        parsed = parse_and_normalize_sql(sql)
        self.assertEqual(parsed.query_type, "read")
        self.assertEqual(parsed.tables, ["orders", "subscriptions", "users"])
        self.assertNotIn("active_users", parsed.tables)
        self.assertNotIn("top_orders", parsed.tables)

    def test_union_and_set_operations(self) -> None:
        sql = """
        SELECT id, email, 'customer' AS source FROM Customers WHERE active = 1
        UNION ALL
        SELECT id, email, 'vendor' AS source FROM Vendors WHERE verified = 1
        """
        parsed = parse_and_normalize_sql(sql)
        self.assertEqual(parsed.query_type, "read")
        self.assertEqual(parsed.tables, ["customers", "vendors"])
        self.assertEqual(len(parsed.where_clauses), 2)

    def test_string_literals_preserve_case_and_are_not_treated_as_tables(self) -> None:
        sql = "SELECT id, Note FROM Audit_Logs WHERE message = 'SELECT * FROM SecretTable' AND tag = 'MixedCase'"
        parsed = parse_and_normalize_sql(sql)
        self.assertEqual(parsed.tables, ["audit_logs"])
        self.assertIn("'SELECT * FROM SecretTable'", parsed.normalized_sql)
        self.assertIn("'MixedCase'", parsed.normalized_sql)

    def test_schema_qualified_and_reserved_identifiers(self) -> None:
        sql = "SELECT `select`, `order`, name FROM semquery_test.Users WHERE `group` = 'A'"
        parsed = parse_and_normalize_sql(sql)
        self.assertEqual(parsed.query_type, "read")
        self.assertEqual(parsed.tables, ["users"])
        self.assertIn("`select`", parsed.normalized_sql)
        self.assertIn("`order`", parsed.normalized_sql)
        self.assertIn("`group`", parsed.normalized_sql)

    def test_write_with_join_and_ddl_variants(self) -> None:
        update_join = """
        UPDATE Orders o
        JOIN Users u ON o.user_id = u.id
        SET o.discount = 10
        WHERE u.tier = 'VIP'
        """
        parsed_update = parse_and_normalize_sql(update_join)
        self.assertEqual(parsed_update.query_type, "write")
        self.assertEqual(parsed_update.tables, ["orders", "users"])

        delete_subquery = "DELETE FROM Sessions WHERE user_id IN (SELECT id FROM Users WHERE banned = 1)"
        parsed_delete = parse_and_normalize_sql(delete_subquery)
        self.assertEqual(parsed_delete.query_type, "write")
        self.assertEqual(parsed_delete.tables, ["sessions", "users"])

        create_stmt = "CREATE TABLE IF NOT EXISTS Reports (id INT PRIMARY KEY, total DECIMAL(10, 2))"
        parsed_create = parse_and_normalize_sql(create_stmt)
        self.assertEqual(parsed_create.query_type, "ddl")
        self.assertEqual(parsed_create.tables, ["reports"])

    def test_invalid_inputs_raise_sql_parse_error(self) -> None:
        bad_inputs = [
            "",
            "   \n\t  ",
            "-- only a comment",
            "SELECT * FROM users; UPDATE users SET age = 1;",
            "SELECT * FROM (SELECT 1",
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(SQLParseError):
                    parse_and_normalize_sql(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
