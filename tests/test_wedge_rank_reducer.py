from __future__ import annotations

import random
import unittest

from wedge_acoust_accum.acoustic_ver_wal import AcousticRuleVersion
from wedge_acoust_accum.chamber_band_intake import WedgeCandidate
from wedge_acoust_accum.wedge_rank_reducer import (
    VersionMismatchError,
    WedgeRankReducer,
)


def _build_samples(count: int = 24, baseline: float = 1e8) -> list[WedgeCandidate]:
    rng = random.Random(42)
    bands, fams = (63.0, 125.0, 250.0), ("melamine-deep", "fiberglass-highq")
    return [
        WedgeCandidate(
            f"c-{i}", "CH-01", f"W-{i % 4}", i, f"WDG-{i}", fams[i % 2], bands[i % 3], 100.0 + i,
            baseline + 415.0 + rng.uniform(-8.0, 8.0), rng.uniform(0.92, 0.99), rng.uniform(85.0, 115.0),
            rng.uniform(0.80, 0.95), rng.uniform(1.02, 1.12), rng.uniform(0.6, 0.95), rng.uniform(0.5, 2.5),
        )
        for i in range(count)
    ]


class TestWedgeRankReducer(unittest.TestCase):
    def test_single_vs_micro_vs_full_batch_exact_parity(self) -> None:
        reducer = WedgeRankReducer()
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=1e8)
        items = _build_samples(24)

        full_b, _ = reducer.reduce_candidates(items, rule)
        full_rep = reducer.finalize_report(full_b, rule)

        single_b = {}
        for item in items:
            s_b, _ = reducer.reduce_candidates([item], rule)
            single_b = reducer.merge_shard_maps([single_b, s_b])
        single_rep = reducer.finalize_report(single_b, rule)

        micro_maps = []
        for i in range(0, len(items), 5):
            m_b, _ = reducer.reduce_candidates(items[i : i + 5], rule)
            micro_maps.append(m_b)
        micro_rep = reducer.finalize_report(reducer.merge_shard_maps(micro_maps), rule)

        self.assertEqual(full_rep.digest, single_rep.digest)
        self.assertEqual(full_rep.digest, micro_rep.digest)
        for a, b, c in zip(full_rep.snapshots, single_rep.snapshots, micro_rep.snapshots):
            self.assertLessEqual(abs(a.mean_impedance - b.mean_impedance), 1e-12)
            self.assertLessEqual(abs(a.variance_impedance - c.variance_impedance), 1e-12)

    def test_shuffled_and_multi_shard_merge_parity(self) -> None:
        reducer = WedgeRankReducer()
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=1e8)
        items = _build_samples(30)
        full_b, _ = reducer.reduce_candidates(items, rule)
        full_rep = reducer.finalize_report(full_b, rule)

        shuffled = list(items)
        random.Random(999).shuffle(shuffled)
        shuf_b, _ = reducer.reduce_candidates(shuffled, rule)
        shuf_rep = reducer.finalize_report(shuf_b, rule)

        shards = [shuffled[i::4] for i in range(4)]
        shard_maps = [reducer.reduce_candidates(s, rule)[0] for s in shards]
        shard_rep = reducer.finalize_report(reducer.merge_shard_maps(shard_maps), rule)

        self.assertEqual(full_rep.digest, shuf_rep.digest)
        self.assertEqual(full_rep.digest, shard_rep.digest)

    def test_high_baseline_offset_variance_preserved_across_shards(self) -> None:
        reducer = WedgeRankReducer()
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=0.0)
        base = 1e9
        vals = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        cands = [
            WedgeCandidate(f"hb-{i}", "CH-01", "W-N", i, f"W-{i}", "melamine-deep", 125.0, 10.0, v, 0.95, 100.0, 0.9, 1.05, 0.8, 1.0)
            for i, v in enumerate(vals)
        ]
        s1, _ = reducer.reduce_candidates(cands[:2], rule)
        s2, _ = reducer.reduce_candidates(cands[2:], rule)
        rep = reducer.finalize_report(reducer.merge_shard_maps([s1, s2]), rule)
        self.assertAlmostEqual(rep.snapshots[0].mean_impedance, base + 2.5, places=9)
        self.assertAlmostEqual(rep.snapshots[0].variance_impedance, 1.25, places=12)

    def test_padding_and_maintenance_candidates_zero_contribution(self) -> None:
        reducer = WedgeRankReducer()
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=1e8)
        items = _build_samples(12)
        clean_b, _ = reducer.reduce_candidates(items, rule)
        clean_rep = reducer.finalize_report(clean_b, rule)

        noisy = list(items) + [
            WedgeCandidate("pad-x", "CH-01", "W-M", 99, "PAD", "melamine-deep", 63.0, 10.0, 1e9, 0.0, 500.0, 0.0, 9.0, 0.0, 100.0, is_padding=True)
        ]
        noisy_b, masked_cnt = reducer.reduce_candidates(noisy, rule)
        noisy_rep = reducer.finalize_report(noisy_b, rule, masked_cnt)
        self.assertEqual(masked_cnt, 1)
        self.assertEqual(clean_rep.digest, noisy_rep.digest)

    def test_late_band_retraction_restores_exact_digest(self) -> None:
        reducer = WedgeRankReducer()
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=1e8)
        items = _build_samples(18)
        base_items, late_items = items[:12], items[12:]

        base_b, _ = reducer.reduce_candidates(base_items, rule)
        all_b, _ = reducer.reduce_candidates(items, rule)
        retracted_b = reducer.retract_candidates(all_b, late_items, rule)

        base_rep = reducer.finalize_report(base_b, rule)
        retracted_rep = reducer.finalize_report(retracted_b, rule)
        self.assertEqual(base_rep.digest, retracted_rep.digest)

    def test_retract_all_records_drops_empty_bucket(self) -> None:
        reducer = WedgeRankReducer()
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=1e8)
        items = _build_samples(4)
        buckets, _ = reducer.reduce_candidates(items, rule)
        empty = reducer.retract_candidates(buckets, items, rule)
        self.assertEqual(len(empty), 0)

    def test_cross_version_merge_raises_version_mismatch(self) -> None:
        reducer = WedgeRankReducer()
        r1 = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=1e8)
        r2 = AcousticRuleVersion(rule_version="v2", baseline_offset_rayl=1e8)
        items = _build_samples(2)
        b1, _ = reducer.reduce_candidates(items[:1], r1)
        b2, _ = reducer.reduce_candidates(items[:1], r2)
        a1 = next(iter(b1.values()))
        a2 = next(iter(b2.values()))
        with self.assertRaises(VersionMismatchError):
            reducer.merge_accumulators(a1, a2)


if __name__ == "__main__":
    unittest.main()
