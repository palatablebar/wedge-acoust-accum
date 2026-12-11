from __future__ import annotations

import json
import unittest

from wedge_acoust_accum.acoustic_ver_wal import AcousticRuleVersion
from wedge_acoust_accum.wedge_replay_bench import (
    WedgeReplayBenchService,
    generate_chamber_dataset,
)


class TestWedgeReplayBench(unittest.TestCase):
    def test_five_mode_plus_padded_parity_report_passes(self) -> None:
        bench = WedgeReplayBenchService(tolerance=1e-12)
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=1e8)
        items = generate_chamber_dataset(num_items=48, seed=9925, include_future_leak=False)
        report = bench.verify_five_mode_parity(items, rule, seed=9925)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.digests_identical)
        self.assertLessEqual(report.max_weight_delta, 1e-12)
        self.assertLessEqual(report.max_metric_delta, 1e-12)
        self.assertEqual(len(report.modes), 6)

    def test_fault_replay_verifies_retraction_isolation_and_extremes(self) -> None:
        bench = WedgeReplayBenchService(tolerance=1e-12)
        summary = bench.run_fault_replay(num_items=60, seed=9925)
        self.assertTrue(summary.overall_passed)
        self.assertTrue(summary.retraction_passed)
        self.assertTrue(summary.version_isolation_ok)
        self.assertTrue(summary.extreme_score_stable)
        self.assertGreaterEqual(summary.future_leak_blocked_count, 1)

    def test_memory_throughput_benchmark_stays_within_linear_bound(self) -> None:
        bench = WedgeReplayBenchService()
        report = bench.run_memory_throughput_bench(items=120, batches=4, seed=9925)
        self.assertEqual(report.total_items, 120)
        self.assertEqual(report.total_batches, 4)
        self.assertGreater(report.items_per_sec, 0.0)
        self.assertGreater(report.peak_memory_kb, 0.0)
        self.assertTrue(report.linear_memory_ok)

    def test_synthetic_dataset_deterministic_for_same_seed(self) -> None:
        d1 = generate_chamber_dataset(num_items=20, seed=1234)
        d2 = generate_chamber_dataset(num_items=20, seed=1234)
        self.assertEqual(d1, d2)

    def test_high_baseline_dataset_maintains_sub_1e12_delta(self) -> None:
        bench = WedgeReplayBenchService(tolerance=1e-12)
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=0.0)
        items = generate_chamber_dataset(
            num_items=36,
            seed=2026,
            include_future_leak=False,
            high_baseline_offset=1e9,
        )
        report = bench.verify_five_mode_parity(items, rule, seed=2026)
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.max_metric_delta, 1e-12)

    def test_fault_replay_to_dict_serializable(self) -> None:
        bench = WedgeReplayBenchService()
        summary = bench.run_fault_replay(num_items=36, seed=9925)
        serialized = json.dumps(summary.to_dict())
        decoded = json.loads(serialized)
        self.assertTrue(decoded["overall_passed"])
        self.assertEqual(len(decoded["modes"]), 6)


if __name__ == "__main__":
    unittest.main()
