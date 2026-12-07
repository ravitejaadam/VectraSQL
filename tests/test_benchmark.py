"""Unit tests for Phase 7 (benchmark.py) latency and QPS helpers."""

import unittest

from benchmark import compute_latency_stats


class TestBenchmarkMetrics(unittest.TestCase):
    """Test percentile, average, and QPS calculations in benchmark.py."""

    def test_compute_latency_stats(self) -> None:
        # 1ms, 2ms, 3ms, 4ms, 5ms over 0.05s total
        durations = [0.001, 0.002, 0.003, 0.004, 0.005]
        stats = compute_latency_stats("Test Path", durations, total_seconds=0.05)

        self.assertEqual(stats.label, "Test Path")
        self.assertEqual(stats.count, 5)
        self.assertAlmostEqual(stats.avg_ms, 3.0)
        self.assertAlmostEqual(stats.p50_ms, 3.0)
        self.assertAlmostEqual(stats.p95_ms, 4.8)
        self.assertAlmostEqual(stats.p99_ms, 4.96)
        self.assertAlmostEqual(stats.qps, 100.0)

    def test_compute_latency_stats_empty_and_single(self) -> None:
        empty = compute_latency_stats("Empty", [], total_seconds=0.0)
        self.assertEqual(empty.count, 0)
        self.assertEqual(empty.avg_ms, 0.0)
        self.assertEqual(empty.qps, 0.0)

        single = compute_latency_stats("Single", [0.01], total_seconds=0.01)
        self.assertAlmostEqual(single.p50_ms, 10.0)
        self.assertAlmostEqual(single.p99_ms, 10.0)
        self.assertAlmostEqual(single.qps, 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
