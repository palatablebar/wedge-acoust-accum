from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import urlopen

from wedge_acoust_accum.cli import main as cli_main
from wedge_acoust_accum.coordinator import AcousticAlignmentCoordinator
from wedge_acoust_accum.http_api import AcousticHttpRouter, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_outputs_valid_diagnostic_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo", "--items", "36", "--seed", "9925"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertTrue(payload["batch_parity_passed"])
        self.assertLessEqual(payload["batch_parity_max_weight_delta"], 1e-12)
        self.assertEqual(payload["active_rule_version"], "v1")

    def test_cli_bench_outputs_throughput_and_memory_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "120", "--batches", "4"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "bench")
        self.assertTrue(payload["linear_memory_ok"])
        self.assertGreater(payload["items_per_sec"], 0.0)

    def test_cli_fault_replay_passes_and_returns_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay", "--items", "48", "--seed", "9925"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["overall_passed"])
        self.assertTrue(payload["digests_identical"])

    def test_http_healthz_and_routes_endpoints(self) -> None:
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            router = AcousticHttpRouter(coord)
            st_h, body_h = router.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")
            st_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            paths = {r["path"] for r in body_r["routes"]}
            self.assertIn("/api/v1/acoustic/wedges", paths)
            self.assertIn("/api/v1/acoustic/state", paths)
            self.assertIn("/api/v1/acoustic/audit", paths)
            self.assertIn("/api/v1/acoustic/rollback", paths)
        finally:
            coord.close()

    def test_http_post_wedges_state_and_audit_flow(self) -> None:
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            router = AcousticHttpRouter(coord)
            req = {
                "batch_key": "http-b-001", "chamber_id": "CH-01", "reference_watermark_ts": 100.0,
                "candidates": [
                    {
                        "candidate_id": "c1", "wall_id": "W-NORTH", "band_hz": 125.0, "event_ts": 90.0,
                        "impedance_rayl": 414.5, "absorption_alpha": 0.97, "cutoff_hz_measured": 92.0,
                        "cavity_damping": 0.89, "standing_wave_ratio": 1.05, "target_relevance": 0.9,
                    },
                    {"candidate_id": "c-future", "wall_id": "W-SOUTH", "band_hz": 125.0, "event_ts": 150.0, "impedance_rayl": 416.0},
                ],
            }
            body = json.dumps(req).encode("utf-8")
            st_post, res_post = router.dispatch("POST", "/api/v1/acoustic/wedges", body)
            self.assertEqual(st_post, 200)
            self.assertFalse(res_post["already_committed"])
            self.assertEqual(res_post["active_count"], 1)
            self.assertEqual(res_post["future_leaked_count"], 1)

            st_dup, res_dup = router.dispatch("POST", "/api/v1/acoustic/wedges", body)
            self.assertEqual(st_dup, 200)
            self.assertTrue(res_dup["already_committed"])

            st_state, res_state = router.dispatch("GET", "/api/v1/acoustic/state?chamber_id=CH-01")
            self.assertEqual(st_state, 200)
            self.assertEqual(res_state["step_index"], 1)

            st_audit, res_audit = router.dispatch("GET", "/api/v1/acoustic/audit?limit=10")
            self.assertEqual(st_audit, 200)
            self.assertEqual(len(res_audit["recent_commits"]), 1)
        finally:
            coord.close()

    def test_http_rollback_and_optimistic_lock_conflict(self) -> None:
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            router = AcousticHttpRouter(coord)
            reg_body = json.dumps(
                {
                    "register_rule": {"rule_version": "v2", "cutoff_hz": 80.0},
                    "activate": True,
                    "expected_current_version": "v1",
                }
            ).encode("utf-8")
            st_reg, res_reg = router.dispatch("POST", "/api/v1/acoustic/rollback", reg_body)
            self.assertEqual(st_reg, 200)
            self.assertEqual(res_reg["active_version"], "v2")

            conflict_body = json.dumps(
                {"target_version": "v1", "expected_current_version": "v1"}
            ).encode("utf-8")
            st_conf, _ = router.dispatch("POST", "/api/v1/acoustic/rollback", conflict_body)
            self.assertEqual(st_conf, 409)

            ok_body = json.dumps(
                {"target_version": "v1", "expected_current_version": "v2", "reason": "test-rb"}
            ).encode("utf-8")
            st_rb, res_rb = router.dispatch("POST", "/api/v1/acoustic/rollback", ok_body)
            self.assertEqual(st_rb, 200)
            self.assertEqual(res_rb["active_version"], "v1")
            self.assertTrue(res_rb["isolated_stale_state"])
        finally:
            coord.close()

    def test_http_unknown_route_returns_404_and_ephemeral_server_smoke(self) -> None:
        coord = AcousticAlignmentCoordinator(":memory:")
        server = create_http_server("127.0.0.1", 0, coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            router = AcousticHttpRouter(coord)
            st_404, body_404 = router.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(st_404, 404)
            self.assertEqual(body_404["error"], "not_found")

            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            coord.close()


if __name__ == "__main__":
    unittest.main()
