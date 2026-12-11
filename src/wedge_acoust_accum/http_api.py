from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from .acoustic_ver_wal.dto import AcousticRuleVersion, BatchContentMismatchError, OptimisticLockError
from .coordinator import AcousticAlignmentCoordinator

ROUTE_TABLE = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version probe"},
    {"method": "GET", "path": "/routes", "summary": "List available acoustic alignment HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/acoustic/wedges", "summary": "Submit and align acoustic wedge candidate batch"},
    {"method": "GET", "path": "/api/v1/acoustic/state", "summary": "Query active rule, weights, watermark, and digest"},
    {"method": "GET", "path": "/api/v1/acoustic/audit", "summary": "Query commits, quarantined walls, and isolation audit"},
    {"method": "POST", "path": "/api/v1/acoustic/rollback", "summary": "Register/switch or roll back acoustic rule version"},
    {"method": "POST", "path": "/api/v1/acoustic/retract", "summary": "Retract a committed batch and rebuild canonical state"},
)


class AcousticHttpRouter:
    """Testable pure-stdlib HTTP request dispatcher for the acoustic alignment API."""

    def __init__(self, coordinator: AcousticAlignmentCoordinator) -> None:
        self._coordinator = coordinator

    def dispatch(self, method: str, raw_path: str, body_bytes: bytes = b"") -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        m = method.upper()

        if m == "GET" and path == "/healthz":
            return int(HTTPStatus.OK), {
                "status": "ok",
                "service": "wedge-acoust-accum",
                "active_rule_version": self._coordinator.store.get_active_rule().rule_version,
            }
        if m == "GET" and path == "/routes":
            return int(HTTPStatus.OK), {"routes": list(ROUTE_TABLE)}
        if m == "GET" and path == "/api/v1/acoustic/state":
            return int(HTTPStatus.OK), self._coordinator.get_state_snapshot(query.get("chamber_id", ["CH-01"])[0])
        if m == "GET" and path == "/api/v1/acoustic/audit":
            try:
                limit = max(1, min(200, int(query.get("limit", ["25"])[0])))
            except ValueError:
                return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_limit"}
            return int(HTTPStatus.OK), self._coordinator.get_audit_report(limit=limit)
        if m == "POST" and path == "/api/v1/acoustic/wedges":
            return self._handle_post_wedges(body_bytes)
        if m == "POST" and path == "/api/v1/acoustic/rollback":
            return self._handle_post_rollback(body_bytes)
        if m == "POST" and path == "/api/v1/acoustic/retract":
            return self._handle_post_retract(body_bytes)
        return int(HTTPStatus.NOT_FOUND), {"error": "not_found", "method": m, "path": path}

    def _handle_post_wedges(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        payload, err = self._decode_json(body_bytes)
        if err is not None or payload is None:
            return int(HTTPStatus.BAD_REQUEST), err or {"error": "invalid_json"}
        batch_key = str(payload.get("batch_key", "")).strip()
        candidates = payload.get("candidates")
        if not batch_key or not isinstance(candidates, list):
            return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_payload", "detail": "batch_key and candidates required"}
        wm_raw = payload.get("reference_watermark_ts")
        try:
            outcome = self._coordinator.align_batch(
                batch_key=batch_key, candidates=candidates,
                reference_watermark_ts=float(wm_raw) if wm_raw is not None else None,
                chamber_id=str(payload.get("chamber_id", "CH-01")),
            )
            return int(HTTPStatus.OK), outcome.to_dict()
        except BatchContentMismatchError as exc:
            return int(HTTPStatus.CONFLICT), {"error": "batch_content_mismatch", "batch_key": batch_key, "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "candidate_validation_failed", "detail": str(exc)}

    def _handle_post_retract(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        payload, err = self._decode_json(body_bytes)
        if err is not None or payload is None:
            return int(HTTPStatus.BAD_REQUEST), err or {"error": "invalid_json"}
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_payload", "detail": "batch_key required"}
        try:
            receipt = self._coordinator.retract_batch(batch_key)
            return int(HTTPStatus.OK), receipt
        except KeyError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": "unknown_batch_key", "detail": str(exc)}

    def _handle_post_rollback(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        payload, err = self._decode_json(body_bytes)
        if err is not None or payload is None:
            return int(HTTPStatus.BAD_REQUEST), err or {"error": "invalid_json"}

        if isinstance(payload.get("register_rule"), dict):
            r = payload["register_rule"]
            try:
                rule = AcousticRuleVersion(
                    rule_version=str(r["rule_version"]), cutoff_hz=float(r.get("cutoff_hz", 100.0)),
                    target_impedance_rayl=float(r.get("target_impedance_rayl", 415.0)),
                    learning_rate=float(r.get("learning_rate", 0.05)), grad_clip_norm=float(r.get("grad_clip_norm", 1.5)),
                    decay_factor=float(r.get("decay_factor", 0.96)), leak_z_threshold=float(r.get("leak_z_threshold", 3.0)),
                    baseline_offset_rayl=float(r.get("baseline_offset_rayl", 0.0)), scale_floor=float(r.get("scale_floor", 1e-9)),
                    weight_temperature=float(r.get("weight_temperature", 1.0)), note=str(r.get("note", "http-registered")),
                )
                self._coordinator.register_rule(rule, bool(payload.get("activate", False)), payload.get("expected_current_version"))
            except OptimisticLockError as exc:
                return int(HTTPStatus.CONFLICT), {"error": "optimistic_lock_conflict", "detail": str(exc)}
            except (KeyError, TypeError, ValueError) as exc:
                return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_rule", "detail": str(exc)}

        target_ver = payload.get("target_version")
        expected_ver = payload.get("expected_current_version")
        if not target_ver or not expected_ver:
            if "register_rule" in payload:
                return int(HTTPStatus.OK), {"status": "registered", "active_version": self._coordinator.store.get_active_rule().rule_version}
            return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_rollback_request"}

        try:
            receipt = self._coordinator.rollback_version(str(target_ver), str(expected_ver), str(payload.get("reason", "http-rollback")))
            return int(HTTPStatus.OK), {
                "previous_version": receipt.previous_version, "active_version": receipt.active_version,
                "checkpoint_id": receipt.checkpoint_id, "reason": receipt.reason,
                "isolated_stale_state": receipt.isolated_stale_state,
            }
        except OptimisticLockError as exc:
            return int(HTTPStatus.CONFLICT), {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except KeyError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": "unknown_rule_version", "detail": str(exc)}

    @staticmethod
    def _decode_json(body_bytes: bytes) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        if not body_bytes:
            return None, {"error": "empty_body"}
        try:
            decoded = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, {"error": "invalid_json", "detail": str(exc)}
        return (decoded, None) if isinstance(decoded, dict) else (None, {"error": "json_object_required"})


def create_http_server(host: str, port: int, coordinator: AcousticAlignmentCoordinator) -> ThreadingHTTPServer:
    """Create a pure-stdlib ThreadingHTTPServer bound to AcousticHttpRouter."""
    router = AcousticHttpRouter(coordinator=coordinator)

    class _AcousticRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _AcousticRequestHandler)
