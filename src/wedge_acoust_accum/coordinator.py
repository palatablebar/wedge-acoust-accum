from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Iterable, Mapping

from .acoustic_ver_wal.dto import AcousticRuleVersion, BatchContentMismatchError, RollbackReceipt
from .acoustic_ver_wal.facade import AcousticVersionWalStore
from .chamber_band_intake.dto import IntakePolicy, WedgeCandidate
from .chamber_band_intake.facade import (
    ChamberBandIntakeService,
    candidate_to_dict,
    fingerprint_intake_result,
    parse_candidate_dict,
)
from .cutoff_score_accum.facade import CutoffScoreAccumulator
from .echo_leak_guard.facade import EchoLeakGuardService
from .impedance_mask_norm.facade import ImpedanceMaskNormalizer
from .wedge_rank_reducer.dto import ReductionReport, ShardAccumulator
from .wedge_rank_reducer.facade import WedgeRankReducer


@dataclass(frozen=True, slots=True)
class PublicationPolicy:
    """Latency and memory budgets governing when a ranking may publish as final.

    The memory budget mirrors the existing stress bench bound
    (``linear_memory_ok`` requires peak < 32768 KB); the latency budget caps how
    long a single request may spend reconciling the commit log before it must
    publish provisionally instead. Calibration constants are seeded from the
    bench and refined from measured rebuilds at runtime.
    """

    max_reconcile_latency_ms: float = 250.0
    max_reconcile_memory_kb: float = 32768.0
    max_pending_batches: int = 64
    calibrated_items_per_sec: float = 5000.0
    calibrated_bytes_per_item: float = 256.0
    memory_safety_factor: float = 2.0


@dataclass(frozen=True, slots=True)
class BatchAlignmentOutcome:
    """End-to-end result of aligning one acoustic wedge candidate batch."""

    batch_key: str
    rule_version: str
    already_committed: bool
    active_count: int
    masked_count: int
    future_leaked_count: int
    watermark_ts: float
    accumulator_digest: str
    step_index: int
    weights: tuple[float, float, float, float]
    quarantined_walls: tuple[str, ...]
    top_wedges: tuple[dict[str, object], ...]
    commit_status: str = "COMMITTED"
    publication: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key, "rule_version": self.rule_version,
            "already_committed": self.already_committed, "active_count": self.active_count,
            "masked_count": self.masked_count, "future_leaked_count": self.future_leaked_count,
            "watermark_ts": self.watermark_ts, "accumulator_digest": self.accumulator_digest,
            "step_index": self.step_index, "weights": list(self.weights),
            "quarantined_walls": list(self.quarantined_walls), "top_wedges": list(self.top_wedges),
            "commit_status": self.commit_status, "publication": dict(self.publication),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "BatchAlignmentOutcome":
        """Rebuild an outcome from its persisted JSON mapping (idempotent replay)."""
        return cls(
            batch_key=str(data["batch_key"]),
            rule_version=str(data["rule_version"]),
            already_committed=bool(data["already_committed"]),
            active_count=int(data["active_count"]),
            masked_count=int(data["masked_count"]),
            future_leaked_count=int(data["future_leaked_count"]),
            watermark_ts=float(data["watermark_ts"]),
            accumulator_digest=str(data["accumulator_digest"]),
            step_index=int(data["step_index"]),
            weights=tuple(float(w) for w in data["weights"]),  # type: ignore[arg-type]
            quarantined_walls=tuple(str(w) for w in data["quarantined_walls"]),  # type: ignore[arg-type]
            top_wedges=tuple(dict(item) for item in data["top_wedges"]),  # type: ignore[arg-type]
            commit_status=str(data.get("commit_status", "COMMITTED")),
            publication=dict(data.get("publication") or {}),  # type: ignore[arg-type]
        )


class AcousticAlignmentCoordinator:
    """Coordinates intake, normalization, shard reduction, gradient accumulation, echo guard, and WAL.

    The SQLite commit log is the single source of truth. Derived state
    (reduction buckets, ranking weights, quarantine walls) is always a
    deterministic replay of the non-retracted commits of the active rule epoch
    in canonical ``batch_key`` order, so concurrent out-of-order submissions,
    retransmissions, late retractions, and restarts all converge to the same
    ranking. Publication of each batch receipt is governed by
    :class:`PublicationPolicy`; every receipt records the decision basis.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        intake_policy: IntakePolicy | None = None,
        publication_policy: PublicationPolicy | None = None,
    ) -> None:
        self._store = AcousticVersionWalStore(db_path=db_path)
        self._intake = ChamberBandIntakeService(policy=intake_policy)
        self._normalizer = ImpedanceMaskNormalizer()
        self._reducer = WedgeRankReducer()
        self._guard = EchoLeakGuardService()
        self._accumulator = CutoffScoreAccumulator(rule=self._store.get_active_rule())
        self._publication_policy = publication_policy or PublicationPolicy()
        self._lock = threading.RLock()
        self._buckets: dict[tuple[str, float, str], ShardAccumulator] = {}
        self._quarantined_walls: set[str] = set()
        self._total_future_blocked = 0
        self._total_masked = 0
        self._reconcile_dirty = False
        self._last_applied_batch_key: str | None = None
        self._applied_batch_count = 0
        self._rebuild_seq = 0
        self._calib_items_per_sec: float | None = None
        self._calib_bytes_per_item: float | None = None
        # Recover derived state from the durable commit log so a restart
        # reproduces exactly the ranking implied by non-retracted commits.
        self._rebuild_from_log()

    @property
    def store(self) -> AcousticVersionWalStore:
        return self._store

    @property
    def publication_policy(self) -> PublicationPolicy:
        return self._publication_policy

    def close(self) -> None:
        self._store.close()

    def register_rule(
        self,
        rule: AcousticRuleVersion,
        activate: bool = False,
        expected_active_version: str | None = None,
    ) -> AcousticRuleVersion:
        with self._lock:
            saved = self._store.register_rule_version(rule, activate=activate, expected_active_version=expected_active_version)
            if activate:
                self._propagate_version_switch(saved, reset_weights=True)
            return saved

    def align_batch(
        self,
        batch_key: str,
        candidates: Iterable[WedgeCandidate | Mapping[str, object]],
        reference_watermark_ts: float | None = None,
        chamber_id: str = "CH-01",
    ) -> BatchAlignmentOutcome:
        """Ingest, normalize, reduce, accumulate gradients, screen echo leaks, and persist idempotently."""
        with self._lock:
            parsed = [c if isinstance(c, WedgeCandidate) else parse_candidate_dict(c) for c in candidates]
            rule = self._store.get_active_rule()
            if rule.rule_version != self._accumulator.rule.rule_version:
                self._propagate_version_switch(rule, reset_weights=True)

            intake_res = self._intake.ingest_batch(parsed, reference_watermark_ts=reference_watermark_ts, chamber_id=chamber_id)
            fingerprint = fingerprint_intake_result(intake_res)

            existing_payload = self._store.get_commit_payload(batch_key)
            if existing_payload is not None:
                stored_fp = existing_payload.get("content_fingerprint")
                if stored_fp is not None and stored_fp != fingerprint:
                    raise BatchContentMismatchError(
                        f"batch_key {batch_key!r} already committed with different content "
                        f"(stored fingerprint {stored_fp}, incoming {fingerprint})"
                    )
                return self._replay_committed_outcome(batch_key, existing_payload)

            self._normalizer.normalize_intake(intake_res, rule)
            payload_meta = {
                "chamber_id": intake_res.chamber_id,
                "future_leaked": len(intake_res.future_leaked_ids),
                "active_count": len(intake_res.active_candidates),
                "masked_count": len(intake_res.masked_candidates),
                "duplicate_candidates": intake_res.duplicate_candidates,
                "content_fingerprint": fingerprint,
                "active_candidates": [candidate_to_dict(c) for c in intake_res.active_candidates],
            }

            is_tail = (not self._reconcile_dirty) and (
                self._last_applied_batch_key is None or batch_key > self._last_applied_batch_key
            )
            if is_tail:
                # Canonical tail append: the incremental result equals the canonical replay.
                merged, prelim = self._stage_batch(intake_res.active_candidates, len(intake_res.masked_candidates), rule)
                self._store.record_band_commit(
                    batch_key, rule.rule_version, len(intake_res.active_candidates),
                    len(intake_res.masked_candidates), intake_res.watermark_ts, prelim.digest,
                    payload_meta=payload_meta, content_fingerprint=fingerprint,
                )
                applied = self._commit_staged(
                    batch_key, intake_res.active_candidates, merged, prelim,
                    masked_count=len(intake_res.masked_candidates),
                    future_leaked_count=len(intake_res.future_leaked_ids),
                    watermark_ts=intake_res.watermark_ts, rule=rule, save_checkpoint=True,
                )
                self._last_applied_batch_key = batch_key
                self._applied_batch_count += 1
                publication = {"mode": "final", "basis": self._publication_basis("tail_append", 0)}
                outcome = self._build_outcome(batch_key, applied, already=False, commit_status="COMMITTED", publication=publication)
                self._store.save_commit_outcome(batch_key, outcome.to_dict())
                return outcome

            # Out-of-order arrival (or reconciliation already pending): persist the
            # commit durably first, then decide within budget whether to reconcile now.
            current_digest = self._reducer.finalize_report(self._buckets, rule).digest
            self._store.record_band_commit(
                batch_key, rule.rule_version, len(intake_res.active_candidates),
                len(intake_res.masked_candidates), intake_res.watermark_ts, current_digest,
                payload_meta=payload_meta, content_fingerprint=fingerprint,
            )
            self._reconcile_dirty = True
            estimate = self._estimate_reconcile()
            pending = int(estimate["committed_batches"]) - self._applied_batch_count
            within_budget = self._within_budget(estimate)
            if within_budget or pending > self._publication_policy.max_pending_batches:
                decision = "reconciled_inline" if within_budget else "forced_pending_cap"
                replay = self._reconcile_now()
                outcome_dict = dict(replay["outcomes"][batch_key])  # type: ignore[index]
                outcome_dict["publication"] = {"mode": "final", "basis": self._publication_basis(decision, 0)}
                self._store.save_commit_outcome(batch_key, outcome_dict)
                return BatchAlignmentOutcome.from_dict(outcome_dict)

            # Budget pressure: publish provisionally from the last reconciled state
            # rather than paying the reconciliation cost on the selection hot path.
            snap = self._accumulator.snapshot_state()
            guard_rep = self._guard.evaluate_and_rank(
                intake_res.active_candidates, rule,
                model_weights=snap.weights,
                snapshots=self._reducer.finalize_report(self._buckets, rule).snapshots,
            )
            publication = {"mode": "provisional", "basis": self._publication_basis("deferred_reconcile", pending, estimate)}
            outcome = BatchAlignmentOutcome(
                batch_key=batch_key, rule_version=rule.rule_version, already_committed=False,
                active_count=len(intake_res.active_candidates), masked_count=len(intake_res.masked_candidates),
                future_leaked_count=len(intake_res.future_leaked_ids), watermark_ts=intake_res.watermark_ts,
                accumulator_digest=current_digest, step_index=snap.step_index, weights=snap.weights,
                quarantined_walls=tuple(sorted(self._quarantined_walls)),
                top_wedges=self._top_items(guard_rep.ranked_wedges),
                commit_status="COMMITTED", publication=publication,
            )
            self._store.save_commit_outcome(batch_key, outcome.to_dict())
            return outcome

    def retract_batch(self, batch_key: str) -> dict[str, object]:
        """Retract a committed batch and rebuild state as if it had never been received.

        The retraction is persisted first, then derived state is rebuilt
        synchronously from the commit log, so once this call returns the
        ranking and quarantine walls equal the never-received baseline and are
        reproducible after a restart.
        """
        with self._lock:
            payload = self._store.get_commit_payload(batch_key)
            if payload is None:
                raise KeyError(f"Unknown batch_key for retraction: {batch_key}")
            retracted_count = int(payload.get("active_count", 0) or 0)
            updated = self._store.retract_band_commit(batch_key, retracted_count, new_digest=None)
            replay = self._reconcile_now()
            rule = self._store.get_active_rule()
            report = self._reducer.finalize_report(self._buckets, rule)
            self._store.update_commit_digest(batch_key, report.digest)
            basis = self._publication_basis("retracted_rebuild", 0)
            basis["reconcile_elapsed_ms"] = round(float(replay["elapsed_ms"]), 3)
            return {
                "batch_key": updated.batch_key, "status": updated.status,
                "retracted_count": updated.retracted_count,
                "accumulator_digest": report.digest,
                "step_index": self._accumulator.snapshot_state().step_index,
                "weights": list(self._accumulator.weights),
                "quarantined_walls": sorted(self._quarantined_walls),
                "publication": {"mode": "final", "basis": basis},
            }

    def rollback_version(
        self,
        target_version: str,
        expected_current_version: str,
        reason: str = "api-rollback",
    ) -> RollbackReceipt:
        """Atomically roll back active rule in SQLite WAL and isolate stale downstream accumulators."""
        with self._lock:
            receipt = self._store.rollback_rule_version(target_version, expected_current_version, reason=reason)
            self._propagate_version_switch(self._store.get_active_rule(), reset_weights=True)
            return receipt

    def get_state_snapshot(self, chamber_id: str = "CH-01") -> dict[str, object]:
        with self._lock:
            decision = "up_to_date"
            pending = 0
            if self._reconcile_dirty:
                estimate = self._estimate_reconcile()
                pending = int(estimate["committed_batches"]) - self._applied_batch_count
                if self._within_budget(estimate) or pending > self._publication_policy.max_pending_batches:
                    self._reconcile_now()
                    decision = "reconciled_inline"
                    pending = 0
                else:
                    decision = "deferred_reconcile"
            rule = self._store.get_active_rule()
            acc_snap = self._accumulator.snapshot_state()
            ckpt = self._store.latest_checkpoint(rule.rule_version)
            wm = self._intake.get_watermark(chamber_id)
            report = self._reducer.finalize_report(self._buckets, rule)
            return {
                "active_rule": rule.to_dict(), "step_index": acc_snap.step_index,
                "weights": list(acc_snap.weights), "pending_active_count": acc_snap.pending_active_count,
                "isolation_events": acc_snap.isolation_events, "watermark_ts": wm.watermark_ts if wm else 0.0,
                "active_buckets": len(report.snapshots), "accumulator_digest": report.digest,
                "latest_checkpoint_id": ckpt.checkpoint_id if ckpt else None,
                "quarantined_walls": sorted(self._quarantined_walls),
                "reconcile_pending": self._reconcile_dirty,
                "pending_reconcile_batches": pending,
                "publication": {
                    "mode": "provisional" if self._reconcile_dirty else "final",
                    "basis": self._publication_basis(decision, pending),
                },
            }

    def get_audit_report(self, limit: int = 25) -> dict[str, object]:
        with self._lock:
            committed_batches, _, _ = self._store.committed_stats()
            return {
                "registered_versions": [r.rule_version for r in self._store.list_rules()],
                "active_version": self._store.get_active_rule().rule_version,
                "total_masked_isolated": self._total_masked,
                "total_future_leaks_blocked": self._total_future_blocked,
                "quarantined_walls": sorted(self._quarantined_walls),
                "reconcile_pending": self._reconcile_dirty,
                "pending_reconcile_batches": committed_batches - self._applied_batch_count,
                "version_isolation_events": [
                    {
                        "previous_version": e.previous_version, "new_version": e.new_version,
                        "discarded_pending_samples": e.discarded_pending_samples, "weights_reset": e.weights_reset,
                    }
                    for e in self._accumulator.recent_isolation_events()
                ],
                "recent_commits": [
                    {
                        "batch_key": c.batch_key, "rule_version": c.rule_version, "status": c.status,
                        "active_count": c.active_count, "masked_count": c.masked_count,
                        "retracted_count": c.retracted_count, "accumulator_digest": c.accumulator_digest,
                    }
                    for c in self._store.list_commits(limit=limit)
                ],
            }

    # ------------------------------------------------------------------
    # Internal deterministic replay and publication-decision machinery
    # ------------------------------------------------------------------

    def _stage_batch(
        self,
        active: tuple[WedgeCandidate, ...],
        masked_count: int,
        rule: AcousticRuleVersion,
    ) -> tuple[dict[tuple[str, float, str], ShardAccumulator], ReductionReport]:
        """Compute the merged bucket view and canonical report without mutating state."""
        batch_buckets, batch_masked = self._reducer.reduce_candidates(active, rule)
        merged = self._reducer.merge_shard_maps([self._buckets, batch_buckets])
        prelim = self._reducer.finalize_report(merged, rule, batch_masked + masked_count)
        return merged, prelim

    def _commit_staged(
        self,
        batch_key: str,
        active: tuple[WedgeCandidate, ...],
        merged: dict[tuple[str, float, str], ShardAccumulator],
        prelim: ReductionReport,
        masked_count: int,
        future_leaked_count: int,
        watermark_ts: float,
        rule: AcousticRuleVersion,
        save_checkpoint: bool,
    ) -> dict[str, object]:
        """Apply a staged batch to derived state and return its outcome fields."""
        self._buckets = merged
        self._total_future_blocked += future_leaked_count
        self._total_masked += masked_count
        self._accumulator.accumulate_micro_batch(active, rule=rule)
        step_res = self._accumulator.step()
        guard_rep = self._guard.evaluate_and_rank(
            active, rule, step_result=step_res, snapshots=prelim.snapshots
        )
        self._quarantined_walls.update(q.wall_id for q in guard_rep.quarantined_walls)
        if save_checkpoint:
            self._store.save_checkpoint(
                f"ckpt-{rule.rule_version}-{step_res.step_index}-{batch_key}",
                rule.rule_version, step_res.step_index, step_res.weights,
                prelim.digest, self._quarantined_walls,
            )
        return {
            "rule_version": rule.rule_version,
            "active_count": len(active),
            "masked_count": masked_count,
            "future_leaked_count": future_leaked_count,
            "watermark_ts": watermark_ts,
            "accumulator_digest": prelim.digest,
            "step_index": step_res.step_index,
            "weights": step_res.weights,
            "quarantined_walls": sorted(self._quarantined_walls),
            "top_wedges": list(self._top_items(guard_rep.ranked_wedges)),
        }

    def _build_outcome(
        self,
        batch_key: str,
        applied: Mapping[str, object],
        already: bool,
        commit_status: str,
        publication: dict[str, object],
    ) -> BatchAlignmentOutcome:
        return BatchAlignmentOutcome(
            batch_key=batch_key,
            rule_version=str(applied["rule_version"]),
            already_committed=already,
            active_count=int(applied["active_count"]),  # type: ignore[arg-type]
            masked_count=int(applied["masked_count"]),  # type: ignore[arg-type]
            future_leaked_count=int(applied["future_leaked_count"]),  # type: ignore[arg-type]
            watermark_ts=float(applied["watermark_ts"]),  # type: ignore[arg-type]
            accumulator_digest=str(applied["accumulator_digest"]),
            step_index=int(applied["step_index"]),  # type: ignore[arg-type]
            weights=tuple(applied["weights"]),  # type: ignore[arg-type]
            quarantined_walls=tuple(applied["quarantined_walls"]),  # type: ignore[arg-type]
            top_wedges=tuple(applied["top_wedges"]),  # type: ignore[arg-type]
            commit_status=commit_status,
            publication=publication,
        )

    def _replay_committed_outcome(self, batch_key: str, payload: Mapping[str, object]) -> BatchAlignmentOutcome:
        """Return the originally published receipt for an identical resubmission."""
        record = self._store.get_commit(batch_key)
        stored = payload.get("outcome")
        if not isinstance(stored, dict):
            # The commit landed without a persisted receipt (crash window or a
            # row written before outcome persistence): reconcile canonically and
            # backfill the receipt, then replay it.
            replay = self._reconcile_now()
            candidate = replay["outcomes"].get(batch_key)  # type: ignore[attr-defined]
            if isinstance(candidate, dict):
                stored = candidate
            elif record is not None:
                snap = self._accumulator.snapshot_state()
                stored = {
                    "batch_key": record.batch_key, "rule_version": record.rule_version,
                    "already_committed": False, "active_count": record.active_count,
                    "masked_count": record.masked_count, "future_leaked_count": 0,
                    "watermark_ts": record.watermark_ts, "accumulator_digest": record.accumulator_digest,
                    "step_index": snap.step_index, "weights": list(snap.weights),
                    "quarantined_walls": sorted(self._quarantined_walls), "top_wedges": [],
                    "commit_status": record.status,
                    "publication": {"mode": "final", "basis": {"decision": "replayed_from_record"}},
                }
            else:  # pragma: no cover - payload implies the row exists
                raise KeyError(f"Unknown batch_key for replay: {batch_key}")
        outcome_dict = dict(stored)
        outcome_dict["already_committed"] = True
        if record is not None:
            outcome_dict["commit_status"] = record.status
        return BatchAlignmentOutcome.from_dict(outcome_dict)

    def _rebuild_from_log(self) -> dict[str, object]:
        """Replay non-retracted commits of the active epoch in canonical order.

        Reconstructs buckets, ranking weights, quarantine walls, and audit
        counters from the durable commit log, backfills any missing persisted
        receipts, and refreshes canonical per-batch digests. The result is
        exactly the state that would exist had the same commits arrived in
        canonical order, which is what makes retraction and restart
        reproducible.
        """
        rule = self._store.get_active_rule()
        committed = self._store.list_committed_batches()
        self._accumulator = CutoffScoreAccumulator(rule=rule)
        self._buckets = {}
        self._quarantined_walls = set()
        self._total_future_blocked = 0
        self._total_masked = 0
        started = time.perf_counter()
        total_items = 0
        payload_bytes = 0
        outcomes: dict[str, dict[str, object]] = {}
        for entry in committed:
            payload = entry.payload
            active = tuple(
                WedgeCandidate(**raw)  # type: ignore[arg-type]
                for raw in payload.get("active_candidates", ())  # type: ignore[union-attr]
            )
            masked_count = int(payload.get("masked_count", entry.record.masked_count))
            future_leaked = int(payload.get("future_leaked", 0))
            total_items += len(active)
            payload_bytes += entry.payload_bytes
            merged, prelim = self._stage_batch(active, masked_count, rule)
            applied = self._commit_staged(
                entry.record.batch_key, active, merged, prelim,
                masked_count=masked_count, future_leaked_count=future_leaked,
                watermark_ts=entry.record.watermark_ts, rule=rule, save_checkpoint=False,
            )
            outcome_dict = self._build_outcome(
                entry.record.batch_key, applied, already=False, commit_status="COMMITTED",
                publication={"mode": "final", "basis": {"decision": "canonical_replay"}},
            ).to_dict()
            outcomes[entry.record.batch_key] = outcome_dict
            if "outcome" not in payload:
                self._store.save_commit_outcome(entry.record.batch_key, outcome_dict)
            if entry.record.accumulator_digest != applied["accumulator_digest"]:
                self._store.update_commit_digest(entry.record.batch_key, str(applied["accumulator_digest"]))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if total_items > 0 and elapsed_ms > 0.0:
            ips = total_items / (elapsed_ms / 1000.0)
            bpi = payload_bytes / max(total_items, 1)
            self._calib_items_per_sec = ips if self._calib_items_per_sec is None else 0.5 * self._calib_items_per_sec + 0.5 * ips
            self._calib_bytes_per_item = bpi if self._calib_bytes_per_item is None else 0.5 * self._calib_bytes_per_item + 0.5 * bpi
        self._reconcile_dirty = False
        self._last_applied_batch_key = committed[-1].record.batch_key if committed else None
        self._applied_batch_count = len(committed)
        self._rebuild_seq += 1
        return {
            "elapsed_ms": elapsed_ms,
            "items": total_items,
            "batches": len(committed),
            "outcomes": outcomes,
        }

    def _reconcile_now(self) -> dict[str, object]:
        """Synchronously rebuild derived state from the commit log and checkpoint it."""
        replay = self._rebuild_from_log()
        if replay["batches"]:
            snap = self._accumulator.snapshot_state()
            last_key = self._last_applied_batch_key
            last_outcome = replay["outcomes"].get(last_key) if last_key else None  # type: ignore[attr-defined]
            self._store.save_checkpoint(
                f"ckpt-{snap.rule_version}-{snap.step_index}-reconcile-{self._rebuild_seq}",
                snap.rule_version, snap.step_index, snap.weights,
                str(last_outcome["accumulator_digest"]) if last_outcome else "",
                self._quarantined_walls,
            )
        return replay

    def _estimate_reconcile(self) -> dict[str, float | int]:
        """Estimate reconcile cost from committed volume and measured calibration."""
        batches, items, payload_bytes = self._store.committed_stats()
        ips = self._calib_items_per_sec or self._publication_policy.calibrated_items_per_sec
        bpi = self._calib_bytes_per_item or self._publication_policy.calibrated_bytes_per_item
        latency_ms = (items / max(ips, 1.0)) * 1000.0
        memory_kb = (
            max(float(payload_bytes), items * bpi) * self._publication_policy.memory_safety_factor
        ) / 1024.0
        return {
            "committed_batches": batches,
            "committed_items": items,
            "latency_ms": latency_ms,
            "memory_kb": memory_kb,
        }

    def _within_budget(self, estimate: Mapping[str, float | int]) -> bool:
        return (
            float(estimate["latency_ms"]) <= self._publication_policy.max_reconcile_latency_ms
            and float(estimate["memory_kb"]) <= self._publication_policy.max_reconcile_memory_kb
        )

    def _publication_basis(
        self,
        decision: str,
        pending: int,
        estimate: Mapping[str, float | int] | None = None,
    ) -> dict[str, object]:
        """Assemble the decision basis recorded into every publication receipt."""
        est = estimate or self._estimate_reconcile()
        return {
            "decision": decision,
            "pending_reconcile_batches": pending,
            "committed_batches": int(est["committed_batches"]),
            "applied_batches": self._applied_batch_count,
            "estimated_reconcile_latency_ms": round(float(est["latency_ms"]), 3),
            "budget_latency_ms": self._publication_policy.max_reconcile_latency_ms,
            "estimated_reconcile_memory_kb": round(float(est["memory_kb"]), 3),
            "budget_memory_kb": self._publication_policy.max_reconcile_memory_kb,
        }

    def _propagate_version_switch(self, new_rule: AcousticRuleVersion, reset_weights: bool = True) -> None:
        self._accumulator.switch_version(new_rule, reset_weights=reset_weights)
        self._buckets.clear()
        self._quarantined_walls.clear()
        self._reconcile_dirty = False
        self._last_applied_batch_key = None
        self._applied_batch_count = 0

    @staticmethod
    def _top_items(ranked: Iterable[object]) -> tuple[dict[str, object], ...]:
        out: list[dict[str, object]] = []
        for item in ranked:
            if not getattr(item, "active"):
                continue
            out.append({
                "rank": getattr(item, "rank"), "wedge_id": getattr(item, "wedge_id"),
                "wall_id": getattr(item, "wall_id"), "band_hz": getattr(item, "band_hz"),
                "normalized_weight": round(float(getattr(item, "normalized_weight")), 8),
            })
            if len(out) >= 5:
                break
        return tuple(out)
