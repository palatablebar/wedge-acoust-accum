from __future__ import annotations

import concurrent.futures
import json
import os
import tempfile
import unittest

from wedge_acoust_accum.acoustic_ver_wal import BatchContentMismatchError
from wedge_acoust_accum.chamber_band_intake import ChamberBandIntakeService
from wedge_acoust_accum.coordinator import AcousticAlignmentCoordinator, PublicationPolicy
from wedge_acoust_accum.http_api import AcousticHttpRouter
from wedge_acoust_accum.wedge_replay_bench import generate_chamber_dataset

_WM = 1700000100.0


def _three_batches(items: int = 48, seed: int = 9925):
    data = generate_chamber_dataset(num_items=items, seed=seed, include_future_leak=False)
    return [("b-001", data[:16]), ("b-002", data[16:32]), ("b-003", data[32:48])]


def _state(coord: AcousticAlignmentCoordinator):
    snap = coord.get_state_snapshot()
    return (
        tuple(snap["weights"]),
        snap["accumulator_digest"],
        tuple(snap["quarantined_walls"]),
        snap["step_index"],
    )


class TestOutOfOrderConcurrentCalibration(unittest.TestCase):
    def test_same_group_different_arrival_orders_converge(self) -> None:
        batches = _three_batches()
        states = []
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            coord = AcousticAlignmentCoordinator(":memory:")
            for idx in order:
                key, items = batches[idx]
                coord.align_batch(key, items, _WM)
            states.append(_state(coord))
            coord.close()
        self.assertEqual(states[0], states[1])
        self.assertEqual(states[0], states[2])

    def test_concurrent_resubmission_converges_to_canonical(self) -> None:
        batches = _three_batches()
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            def submit(order: list[int]) -> None:
                for idx in order:
                    key, items = batches[idx]
                    coord.align_batch(key, items, _WM)

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(submit, [[0, 1, 2], [2, 0, 1], [1, 2, 0]]))

            ref = AcousticAlignmentCoordinator(":memory:")
            try:
                for key, items in sorted(batches):
                    ref.align_batch(key, items, _WM)
                self.assertEqual(_state(coord), _state(ref))
            finally:
                ref.close()
        finally:
            coord.close()

    def test_split_vs_merged_group_shares_reduction_digest(self) -> None:
        batches = _three_batches()
        merged = AcousticAlignmentCoordinator(":memory:")
        split = AcousticAlignmentCoordinator(":memory:")
        try:
            all_items = [c for _, items in batches for c in items]
            merged.align_batch("b-all", all_items, _WM)
            for key, items in batches:
                split.align_batch(key, items, _WM)
            self.assertEqual(
                merged.get_state_snapshot()["accumulator_digest"],
                split.get_state_snapshot()["accumulator_digest"],
            )
        finally:
            merged.close()
            split.close()


class TestIdempotentReplayAndDedup(unittest.TestCase):
    def test_retransmission_returns_identical_receipt(self) -> None:
        batches = _three_batches()
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            first = coord.align_batch("b-001", batches[0][1], _WM)
            coord.align_batch("b-002", batches[1][1], _WM)  # advance weights in between
            second = coord.align_batch("b-001", batches[0][1], _WM)
            self.assertFalse(first.already_committed)
            self.assertTrue(second.already_committed)
            self.assertEqual(first.top_wedges, second.top_wedges)
            self.assertEqual(first.weights, second.weights)
            self.assertEqual(first.accumulator_digest, second.accumulator_digest)
            self.assertEqual(first.step_index, second.step_index)
            self.assertEqual(first.publication, second.publication)
        finally:
            coord.close()

    def test_duplicate_candidates_counted_once(self) -> None:
        batches = _three_batches()
        unique_items = batches[0][1]
        svc_a = ChamberBandIntakeService()
        svc_b = ChamberBandIntakeService()
        res_unique = svc_a.ingest_batch(unique_items, reference_watermark_ts=_WM)
        res_dup = svc_b.ingest_batch(unique_items + list(unique_items), reference_watermark_ts=_WM)
        self.assertEqual(res_dup.duplicate_candidates, len(unique_items))
        self.assertEqual(
            [c.candidate_id for c in res_dup.active_candidates],
            [c.candidate_id for c in res_unique.active_candidates],
        )

        coord_unique = AcousticAlignmentCoordinator(":memory:")
        coord_dup = AcousticAlignmentCoordinator(":memory:")
        try:
            out_unique = coord_unique.align_batch("b-001", unique_items, _WM)
            out_dup = coord_dup.align_batch("b-001", unique_items + list(unique_items), _WM)
            self.assertEqual(out_dup.active_count, out_unique.active_count)
            self.assertEqual(out_dup.accumulator_digest, out_unique.accumulator_digest)
            self.assertEqual(out_dup.weights, out_unique.weights)
        finally:
            coord_unique.close()
            coord_dup.close()

    def test_same_batch_key_different_content_rejected(self) -> None:
        batches = _three_batches()
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            coord.align_batch("b-001", batches[0][1], _WM)
            with self.assertRaises(BatchContentMismatchError):
                coord.align_batch("b-001", batches[1][1], _WM)
        finally:
            coord.close()

    def test_http_same_batch_key_different_content_returns_409(self) -> None:
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            router = AcousticHttpRouter(coord)
            base = {"batch_key": "b-001", "reference_watermark_ts": _WM, "candidates": [
                {"candidate_id": "c1", "wall_id": "W-NORTH", "band_hz": 125.0, "event_ts": 90.0,
                 "impedance_rayl": 414.5, "absorption_alpha": 0.97},
            ]}
            st_ok, _ = router.dispatch("POST", "/api/v1/acoustic/wedges", json.dumps(base).encode())
            self.assertEqual(st_ok, 200)
            altered = dict(base)
            altered["candidates"] = [dict(base["candidates"][0], impedance_rayl=500.0)]
            st_conf, body = router.dispatch("POST", "/api/v1/acoustic/wedges", json.dumps(altered).encode())
            self.assertEqual(st_conf, 409)
            self.assertEqual(body["error"], "batch_content_mismatch")
            identical = json.loads(json.dumps(base))
            st_dup, body_dup = router.dispatch("POST", "/api/v1/acoustic/wedges", json.dumps(identical).encode())
            self.assertEqual(st_dup, 200)
            self.assertTrue(body_dup["already_committed"])
        finally:
            coord.close()


class TestRetractionAndRestart(unittest.TestCase):
    def test_retract_restores_never_received_state(self) -> None:
        batches = _three_batches()
        coord = AcousticAlignmentCoordinator(":memory:")
        ref = AcousticAlignmentCoordinator(":memory:")
        try:
            for key, items in batches:
                coord.align_batch(key, items, _WM)
            ref.align_batch("b-001", batches[0][1], _WM)
            ref.align_batch("b-003", batches[2][1], _WM)
            receipt = coord.retract_batch("b-002")
            self.assertEqual(receipt["status"], "RETRACTED")
            self.assertEqual(receipt["retracted_count"], sum(
                1 for c in batches[1][1]
                if not (c.is_padding or c.is_empty_slot or c.is_maintenance_wall)
            ))
            self.assertEqual(receipt["publication"]["mode"], "final")
            self.assertEqual(_state(coord), _state(ref))
        finally:
            coord.close()
            ref.close()

    def test_retract_unknown_batch_raises(self) -> None:
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            with self.assertRaises(KeyError):
                coord.retract_batch("b-missing")
        finally:
            coord.close()

    def test_restart_reproduces_post_retraction_state(self) -> None:
        batches = _three_batches()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "acoustic.db")
            coord = AcousticAlignmentCoordinator(db_path)
            for key, items in batches:
                coord.align_batch(key, items, _WM)
            coord.retract_batch("b-002")
            before = _state(coord)
            coord.close()

            ref = AcousticAlignmentCoordinator(":memory:")
            ref.align_batch("b-001", batches[0][1], _WM)
            ref.align_batch("b-003", batches[2][1], _WM)
            expected = _state(ref)
            ref.close()
            self.assertEqual(before, expected)

            reopened = AcousticAlignmentCoordinator(db_path)
            try:
                self.assertEqual(_state(reopened), expected)
                # Retransmission after restart replays the persisted receipt.
                replay = reopened.align_batch("b-001", batches[0][1], _WM)
                self.assertTrue(replay.already_committed)
                self.assertEqual(_state(reopened), expected)
                # A retracted batch stays retracted and does not resurrect.
                resub = reopened.align_batch("b-002", batches[1][1], _WM)
                self.assertEqual(resub.commit_status, "RETRACTED")
                self.assertEqual(_state(reopened), expected)
            finally:
                reopened.close()

    def test_rollback_fences_old_generation_across_restart(self) -> None:
        from wedge_acoust_accum.acoustic_ver_wal import AcousticRuleVersion

        batches = _three_batches()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "acoustic.db")
            coord = AcousticAlignmentCoordinator(db_path)
            coord.align_batch("b-001", batches[0][1], _WM)
            coord.register_rule(AcousticRuleVersion(rule_version="v2", cutoff_hz=80.0), activate=True)
            coord.align_batch("b-002", batches[1][1], _WM)
            coord.rollback_version("v1", "v2")
            coord.close()

            reopened = AcousticAlignmentCoordinator(db_path)
            try:
                snap = reopened.get_state_snapshot()
                self.assertEqual(snap["step_index"], 0)
                self.assertEqual(snap["active_buckets"], 0)
                self.assertEqual(snap["active_rule"]["rule_version"], "v1")
            finally:
                reopened.close()


class TestPublicationDecision(unittest.TestCase):
    def test_tail_append_publishes_final_with_basis(self) -> None:
        batches = _three_batches()
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            outcome = coord.align_batch("b-001", batches[0][1], _WM)
            publication = outcome.publication
            self.assertEqual(publication["mode"], "final")
            basis = publication["basis"]
            self.assertEqual(basis["decision"], "tail_append")
            self.assertIn("budget_latency_ms", basis)
            self.assertIn("budget_memory_kb", basis)
            self.assertEqual(basis["budget_memory_kb"], 32768.0)
            self.assertIn("estimated_reconcile_latency_ms", basis)
            self.assertIn("estimated_reconcile_memory_kb", basis)
        finally:
            coord.close()

    def test_out_of_order_reconciles_inline_within_budget(self) -> None:
        batches = _three_batches()
        coord = AcousticAlignmentCoordinator(":memory:")
        ref = AcousticAlignmentCoordinator(":memory:")
        try:
            coord.align_batch("b-003", batches[2][1], _WM)
            out = coord.align_batch("b-001", batches[0][1], _WM)
            self.assertEqual(out.publication["mode"], "final")
            self.assertEqual(out.publication["basis"]["decision"], "reconciled_inline")
            coord.align_batch("b-002", batches[1][1], _WM)
            for key, items in batches:
                ref.align_batch(key, items, _WM)
            self.assertEqual(_state(coord), _state(ref))
        finally:
            coord.close()
            ref.close()

    def test_budget_pressure_defers_then_recovers(self) -> None:
        batches = _three_batches()
        tight = PublicationPolicy(max_reconcile_latency_ms=0.0, max_pending_batches=1000)
        coord = AcousticAlignmentCoordinator(":memory:", publication_policy=tight)
        ref = AcousticAlignmentCoordinator(":memory:")
        try:
            coord.align_batch("b-002", batches[1][1], _WM)
            out = coord.align_batch("b-001", batches[0][1], _WM)
            self.assertEqual(out.publication["mode"], "provisional")
            basis = out.publication["basis"]
            self.assertEqual(basis["decision"], "deferred_reconcile")
            self.assertEqual(basis["pending_reconcile_batches"], 1)
            self.assertGreater(basis["estimated_reconcile_latency_ms"], basis["budget_latency_ms"])

            snap = coord.get_state_snapshot()
            self.assertTrue(snap["reconcile_pending"])
            self.assertEqual(snap["pending_reconcile_batches"], 1)
            self.assertEqual(snap["publication"]["mode"], "provisional")
            audit = coord.get_audit_report()
            self.assertTrue(audit["reconcile_pending"])

            # Retraction reconciles synchronously even under a zero budget.
            coord.retract_batch("b-002")
            ref.align_batch("b-001", batches[0][1], _WM)
            self.assertEqual(_state(coord), _state(ref))
            self.assertFalse(coord.get_state_snapshot()["reconcile_pending"])
        finally:
            coord.close()
            ref.close()

    def test_pending_cap_forces_reconcile(self) -> None:
        batches = _three_batches()
        policy = PublicationPolicy(max_reconcile_latency_ms=0.0, max_pending_batches=1)
        coord = AcousticAlignmentCoordinator(":memory:", publication_policy=policy)
        try:
            coord.align_batch("b-003", batches[2][1], _WM)
            deferred = coord.align_batch("b-001", batches[0][1], _WM)
            self.assertEqual(deferred.publication["mode"], "provisional")
            forced = coord.align_batch("b-002", batches[1][1], _WM)
            self.assertEqual(forced.publication["mode"], "final")
            self.assertEqual(forced.publication["basis"]["decision"], "forced_pending_cap")
            self.assertFalse(coord.get_state_snapshot()["reconcile_pending"])
        finally:
            coord.close()

    def test_http_retract_endpoint_and_unknown_404(self) -> None:
        batches = _three_batches()
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            router = AcousticHttpRouter(coord)
            for key, items in batches:
                body = json.dumps({
                    "batch_key": key, "reference_watermark_ts": _WM,
                    "candidates": [json.loads(json.dumps(dataclasses_asdict(c))) for c in items],
                }).encode()
                st, _ = router.dispatch("POST", "/api/v1/acoustic/wedges", body)
                self.assertEqual(st, 200)
            st_rb, body_rb = router.dispatch(
                "POST", "/api/v1/acoustic/retract", json.dumps({"batch_key": "b-002"}).encode()
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(body_rb["status"], "RETRACTED")
            self.assertEqual(body_rb["publication"]["mode"], "final")
            st_404, body_404 = router.dispatch(
                "POST", "/api/v1/acoustic/retract", json.dumps({"batch_key": "b-nope"}).encode()
            )
            self.assertEqual(st_404, 404)
            self.assertEqual(body_404["error"], "unknown_batch_key")
            st_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertIn("/api/v1/acoustic/retract", {r["path"] for r in body_r["routes"]})
        finally:
            coord.close()


def dataclasses_asdict(cand) -> dict:
    import dataclasses

    return dataclasses.asdict(cand)


if __name__ == "__main__":
    unittest.main()
