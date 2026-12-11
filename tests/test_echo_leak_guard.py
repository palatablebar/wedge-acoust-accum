from __future__ import annotations

import math
import unittest

from wedge_acoust_accum.acoustic_ver_wal import AcousticRuleVersion
from wedge_acoust_accum.chamber_band_intake import WedgeCandidate
from wedge_acoust_accum.echo_leak_guard import (
    EchoLeakGuardService,
    compute_shifted_weights,
)


def _wall_cand(
    cid: str,
    wall: str,
    swr: float = 1.05,
    alpha: float = 0.96,
    raw_logit: float = 0.0,
    pad: bool = False,
) -> WedgeCandidate:
    return WedgeCandidate(
        candidate_id=cid,
        chamber_id="CH-01",
        wall_id=wall,
        slot_index=0,
        wedge_id=f"WDG-{cid}",
        wedge_family="melamine-deep",
        band_hz=100.0,
        event_ts=10.0,
        impedance_rayl=415.0,
        absorption_alpha=alpha,
        cutoff_hz_measured=95.0,
        cavity_damping=0.88,
        standing_wave_ratio=swr,
        target_relevance=0.85,
        sample_weight=1.0,
        is_padding=pad,
        raw_logit=raw_logit,
    )


class TestEchoLeakGuard(unittest.TestCase):
    def test_extreme_positive_and_negative_logits_no_overflow_or_underflow(self) -> None:
        weights = compute_shifted_weights(
            scores=[1e6, 1e6 - 1.0, -1e6],
            active_mask=[True, True, True],
            temperature=1.0,
        )
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertGreater(weights[0], weights[1])
        self.assertEqual(weights[2], 0.0)

    def test_inactive_mask_strictly_zero_weight_even_with_huge_logit(self) -> None:
        weights = compute_shifted_weights(
            scores=[1.0, 2.0, 1e9],
            active_mask=[True, True, False],
            temperature=1.0,
        )
        self.assertEqual(weights[2], 0.0)
        self.assertAlmostEqual(weights[0] + weights[1], 1.0, places=12)

    def test_low_frequency_outlier_wall_quarantined(self) -> None:
        svc = EchoLeakGuardService()
        rule = AcousticRuleVersion(rule_version="v1", cutoff_hz=100.0, leak_z_threshold=2.5)
        items = [
            _wall_cand("n1", "W-NORTH", swr=1.05, alpha=0.97),
            _wall_cand("s1", "W-SOUTH", swr=1.06, alpha=0.96),
            _wall_cand("e1", "W-EAST", swr=1.04, alpha=0.98),
            _wall_cand("w1", "W-WEST", swr=1.05, alpha=0.97),
            _wall_cand("bad", "W-CEIL", swr=2.10, alpha=0.68),
        ]
        report = svc.evaluate_and_rank(items, rule)
        q_walls = [q.wall_id for q in report.quarantined_walls]
        self.assertEqual(q_walls, ["W-CEIL"])

    def test_quarantined_wall_excluded_from_active_ranking(self) -> None:
        svc = EchoLeakGuardService()
        rule = AcousticRuleVersion(rule_version="v1", cutoff_hz=100.0)
        items = [
            _wall_cand("ok1", "W-NORTH", swr=1.04, alpha=0.97, raw_logit=1.0),
            _wall_cand("ok2", "W-SOUTH", swr=1.05, alpha=0.96, raw_logit=0.5),
            _wall_cand("bad", "W-CEIL", swr=2.40, alpha=0.60, raw_logit=1000.0),
        ]
        report = svc.evaluate_and_rank(items, rule)
        by_id = {item.candidate_id: item for item in report.ranked_wedges}
        self.assertFalse(by_id["bad"].active)
        self.assertEqual(by_id["bad"].normalized_weight, 0.0)
        self.assertAlmostEqual(report.weight_sum, 1.0, places=12)

    def test_deterministic_tie_breaking_on_equal_scores(self) -> None:
        svc = EchoLeakGuardService()
        rule = AcousticRuleVersion(rule_version="v1")
        items = [
            _wall_cand("b", "W-NORTH", raw_logit=1.0),
            _wall_cand("a", "W-NORTH", raw_logit=1.0),
        ]
        rep1 = svc.evaluate_and_rank(items, rule)
        rep2 = svc.evaluate_and_rank(list(reversed(items)), rule)
        self.assertEqual(
            [r.candidate_id for r in rep1.ranked_wedges],
            ["a", "b"],
        )
        self.assertEqual(
            [r.candidate_id for r in rep1.ranked_wedges],
            [r.candidate_id for r in rep2.ranked_wedges],
        )

    def test_all_masked_candidates_return_zero_weights_safely(self) -> None:
        svc = EchoLeakGuardService()
        rule = AcousticRuleVersion(rule_version="v1")
        items = [_wall_cand("p1", "W-N", pad=True), _wall_cand("p2", "W-S", pad=True)]
        rep = svc.evaluate_and_rank(items, rule)
        self.assertEqual(rep.weight_sum, 0.0)
        self.assertTrue(all(not r.active and r.normalized_weight == 0.0 for r in rep.ranked_wedges))


if __name__ == "__main__":
    unittest.main()
