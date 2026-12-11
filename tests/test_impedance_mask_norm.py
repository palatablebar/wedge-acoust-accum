from __future__ import annotations

from decimal import Decimal
import unittest

from wedge_acoust_accum.acoustic_ver_wal import AcousticRuleVersion
from wedge_acoust_accum.chamber_band_intake import WedgeCandidate
from wedge_acoust_accum.impedance_mask_norm import ImpedanceMaskNormalizer


def _cand(
    cid: str,
    band: float = 125.0,
    imp: float = 415.0,
    alpha: float = 0.95,
    pad: bool = False,
) -> WedgeCandidate:
    return WedgeCandidate(
        candidate_id=cid,
        chamber_id="CH-01",
        wall_id="W-NORTH",
        slot_index=0,
        wedge_id=f"W-{cid}",
        wedge_family="melamine-deep",
        band_hz=band,
        event_ts=10.0,
        impedance_rayl=imp,
        absorption_alpha=alpha,
        cutoff_hz_measured=95.0,
        cavity_damping=0.85,
        standing_wave_ratio=1.05,
        target_relevance=0.9,
        sample_weight=1.0,
        is_padding=pad,
    )


class TestImpedanceMaskNorm(unittest.TestCase):
    def test_high_baseline_offset_no_catastrophic_cancellation(self) -> None:
        norm = ImpedanceMaskNormalizer()
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=0.0)
        base = 1e9
        items = [
            _cand("a", imp=base + 1.0, alpha=0.94),
            _cand("b", imp=base + 2.0, alpha=0.96),
            _cand("c", imp=base + 3.0, alpha=0.98),
        ]
        summary = norm.normalize_candidates(items, [], rule)
        stats = summary.band_stats[125.0]
        expected_std = (Decimal("2") / Decimal("3")).sqrt()
        self.assertAlmostEqual(float(stats.mean_impedance), base + 2.0, places=9)
        self.assertAlmostEqual(float(stats.std_impedance), float(expected_std), places=12)
        self.assertFalse(stats.zero_variance_guarded)

    def test_zero_variance_band_guarded_no_nan(self) -> None:
        norm = ImpedanceMaskNormalizer()
        rule = AcousticRuleVersion(rule_version="v1")
        items = [
            _cand("a", imp=415.0, alpha=0.95),
            _cand("b", imp=415.0, alpha=0.95),
            _cand("c", imp=415.0, alpha=0.95),
        ]
        summary = norm.normalize_candidates(items, [], rule)
        stats = summary.band_stats[125.0]
        self.assertTrue(stats.zero_variance_guarded)
        self.assertIn(125.0, summary.zero_variance_bands)
        for rec in summary.records:
            self.assertEqual(rec.norm_impedance, Decimal("0"))
            self.assertEqual(rec.norm_absorption, Decimal("0"))

    def test_empty_band_bucket_all_masked_guarded(self) -> None:
        norm = ImpedanceMaskNormalizer()
        rule = AcousticRuleVersion(rule_version="v1")
        masked = [_cand("m1", band=63.0, pad=True), _cand("m2", band=63.0, pad=True)]
        summary = norm.normalize_candidates([], masked, rule)
        stats = summary.band_stats[63.0]
        self.assertTrue(stats.empty_bucket)
        self.assertEqual(stats.active_count, 0)
        self.assertEqual(stats.masked_count, 2)
        self.assertIn(63.0, summary.empty_bands)

    def test_masked_candidates_have_exact_zero_contribution(self) -> None:
        norm = ImpedanceMaskNormalizer()
        rule = AcousticRuleVersion(rule_version="v1")
        active = [_cand("a", imp=410.0), _cand("b", imp=420.0)]
        masked = [_cand("m", imp=999999.0, alpha=0.01, pad=True)]
        summary = norm.normalize_candidates(active, masked, rule)
        stats = summary.band_stats[125.0]
        self.assertAlmostEqual(float(stats.mean_impedance), 415.0, places=12)
        masked_rec = [r for r in summary.records if not r.active][0]
        self.assertEqual(masked_rec.mask_weight, Decimal("0"))
        self.assertEqual(masked_rec.norm_impedance, Decimal("0"))

    def test_rule_version_and_baseline_offset_propagated(self) -> None:
        norm = ImpedanceMaskNormalizer()
        rule = AcousticRuleVersion(rule_version="v-custom", baseline_offset_rayl=400.0)
        items = [_cand("a", imp=410.0), _cand("b", imp=420.0)]
        summary = norm.normalize_candidates(items, [], rule)
        self.assertEqual(summary.rule_version, "v-custom")
        self.assertAlmostEqual(float(summary.band_stats[125.0].mean_impedance), 15.0, places=12)
        self.assertTrue(all(r.rule_version == "v-custom" for r in summary.records))

    def test_single_active_candidate_zero_std_guard(self) -> None:
        norm = ImpedanceMaskNormalizer()
        rule = AcousticRuleVersion(rule_version="v1")
        summary = norm.normalize_candidates([_cand("solo", imp=418.0)], [], rule)
        stats = summary.band_stats[125.0]
        self.assertEqual(stats.active_count, 1)
        self.assertTrue(stats.zero_variance_guarded)
        self.assertEqual(summary.records[0].norm_impedance, Decimal("0"))


if __name__ == "__main__":
    unittest.main()
