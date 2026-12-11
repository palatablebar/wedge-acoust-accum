from __future__ import annotations

import math
import unittest

from wedge_acoust_accum.chamber_band_intake import (
    ChamberBandIntakeService,
    IntakePolicy,
    WedgeCandidate,
    parse_candidate_dict,
)


def _make_candidate(
    cid: str,
    wall: str = "W-NORTH",
    slot: int = 1,
    band: float = 125.0,
    ts: float = 100.0,
    imp: float = 415.0,
    alpha: float = 0.96,
    weight: float = 1.0,
    maint: bool = False,
    empty: bool = False,
    pad: bool = False,
) -> WedgeCandidate:
    return WedgeCandidate(
        candidate_id=cid,
        chamber_id="CH-01",
        wall_id=wall,
        slot_index=slot,
        wedge_id=f"WDG-{cid}",
        wedge_family="melamine-deep",
        band_hz=band,
        event_ts=ts,
        impedance_rayl=imp,
        absorption_alpha=alpha,
        cutoff_hz_measured=95.0,
        cavity_damping=0.88,
        standing_wave_ratio=1.06,
        target_relevance=0.85,
        sample_weight=weight,
        is_maintenance_wall=maint,
        is_empty_slot=empty,
        is_padding=pad,
    )


class TestChamberBandIntake(unittest.TestCase):
    def test_canonical_ordering_invariant_to_permutation(self) -> None:
        svc = ChamberBandIntakeService()
        c1 = _make_candidate("c1", wall="W-EAST", slot=2, band=250.0, ts=10.0)
        c2 = _make_candidate("c2", wall="W-NORTH", slot=1, band=125.0, ts=12.0)
        c3 = _make_candidate("c3", wall="W-NORTH", slot=0, band=125.0, ts=15.0)
        res_a = svc.ingest_batch([c1, c2, c3], reference_watermark_ts=20.0)
        res_b = svc.ingest_batch([c3, c1, c2], reference_watermark_ts=20.0)
        ids_a = [c.candidate_id for c in res_a.active_candidates]
        ids_b = [c.candidate_id for c in res_b.active_candidates]
        self.assertEqual(ids_a, ["c3", "c2", "c1"])
        self.assertEqual(ids_a, ids_b)

    def test_causal_watermark_blocks_future_window_leak(self) -> None:
        svc = ChamberBandIntakeService(IntakePolicy(max_future_skew_s=0.0))
        past = _make_candidate("past", ts=100.0)
        exact = _make_candidate("exact", ts=120.0)
        future = _make_candidate("future", ts=120.5)
        res = svc.ingest_batch([past, exact, future], reference_watermark_ts=120.0)
        self.assertEqual([c.candidate_id for c in res.active_candidates], ["exact", "past"])
        self.assertEqual(res.future_leaked_ids, ("future",))
        self.assertEqual(res.total_received, 3)

    def test_watermark_monotonic_no_regression(self) -> None:
        svc = ChamberBandIntakeService()
        wm1 = svc.register_watermark("CH-01", 200.0)
        wm2 = svc.register_watermark("CH-01", 150.0)
        self.assertEqual(wm1.watermark_ts, 200.0)
        self.assertEqual(wm2.watermark_ts, 200.0)

    def test_maintenance_wall_empty_slot_padding_masked(self) -> None:
        svc = ChamberBandIntakeService()
        good = _make_candidate("good", ts=10.0)
        maint = _make_candidate("maint", ts=10.0, maint=True)
        empty = _make_candidate("empty", ts=10.0, empty=True)
        pad = _make_candidate("pad", ts=10.0, pad=True)
        res = svc.ingest_batch([good, maint, empty, pad], reference_watermark_ts=20.0)
        self.assertEqual([c.candidate_id for c in res.active_candidates], ["good"])
        self.assertEqual(len(res.masked_candidates), 3)
        reasons = {e.candidate_id: e.reason for e in res.exclusions}
        self.assertEqual(reasons["maint"], "maintenance_wall")
        self.assertEqual(reasons["empty"], "empty_slot")
        self.assertEqual(reasons["pad"], "padding_slot")

    def test_sentinel_and_non_finite_metrics_isolated(self) -> None:
        svc = ChamberBandIntakeService()
        sent = _make_candidate("sent", ts=10.0, imp=-9999.0)
        nan_c = _make_candidate("nan_c", ts=10.0, imp=math.nan)
        bad_alpha = _make_candidate("bad_a", ts=10.0, alpha=1.5)
        zero_w = _make_candidate("zero_w", ts=10.0, weight=0.0)
        res = svc.ingest_batch([sent, nan_c, bad_alpha, zero_w], reference_watermark_ts=20.0)
        self.assertEqual(len(res.active_candidates), 0)
        self.assertEqual(len(res.masked_candidates), 4)

    def test_bounded_chamber_watermark_eviction(self) -> None:
        svc = ChamberBandIntakeService(IntakePolicy(max_chambers=3))
        for idx in range(5):
            svc.register_watermark(f"CH-{idx}", float(idx * 10))
        self.assertIsNone(svc.get_watermark("CH-0"))
        self.assertIsNone(svc.get_watermark("CH-1"))
        self.assertIsNotNone(svc.get_watermark("CH-4"))

    def test_parse_candidate_dict_defaults_and_types(self) -> None:
        cand = parse_candidate_dict({"candidate_id": "raw-1", "impedance_rayl": 422.5})
        self.assertEqual(cand.candidate_id, "raw-1")
        self.assertEqual(cand.impedance_rayl, 422.5)
        self.assertFalse(cand.is_padding)
        self.assertEqual(cand.chamber_id, "CH-01")


if __name__ == "__main__":
    unittest.main()
