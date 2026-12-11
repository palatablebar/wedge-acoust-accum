from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .acoustic_ver_wal.dto import AcousticRuleVersion, RollbackReceipt
from .acoustic_ver_wal.facade import AcousticVersionWalStore
from .chamber_band_intake.dto import IntakePolicy, WedgeCandidate
from .chamber_band_intake.facade import ChamberBandIntakeService, parse_candidate_dict
from .cutoff_score_accum.facade import CutoffScoreAccumulator
from .echo_leak_guard.facade import EchoLeakGuardService
from .impedance_mask_norm.facade import ImpedanceMaskNormalizer
from .wedge_rank_reducer.dto import ShardAccumulator
from .wedge_rank_reducer.facade import WedgeRankReducer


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

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key, "rule_version": self.rule_version,
            "already_committed": self.already_committed, "active_count": self.active_count,
            "masked_count": self.masked_count, "future_leaked_count": self.future_leaked_count,
            "watermark_ts": self.watermark_ts, "accumulator_digest": self.accumulator_digest,
            "step_index": self.step_index, "weights": list(self.weights),
            "quarantined_walls": list(self.quarantined_walls), "top_wedges": list(self.top_wedges),
        }


class AcousticAlignmentCoordinator:
    """Coordinates intake, normalization, shard reduction, gradient accumulation, echo guard, and WAL."""

    def __init__(self, db_path: str | Path = ":memory:", intake_policy: IntakePolicy | None = None) -> None:
        self._store = AcousticVersionWalStore(db_path=db_path)
        self._intake = ChamberBandIntakeService(policy=intake_policy)
        self._normalizer = ImpedanceMaskNormalizer()
        self._reducer = WedgeRankReducer()
        self._guard = EchoLeakGuardService()
        self._accumulator = CutoffScoreAccumulator(rule=self._store.get_active_rule())
        self._buckets: dict[tuple[str, float, str], ShardAccumulator] = {}
        self._batch_active_cache: dict[str, tuple[WedgeCandidate, ...]] = {}
        self._quarantined_walls: set[str] = set()
        self._total_future_blocked = 0
        self._total_masked = 0

    @property
    def store(self) -> AcousticVersionWalStore:
        return self._store

    def close(self) -> None:
        self._store.close()

    def register_rule(
        self,
        rule: AcousticRuleVersion,
        activate: bool = False,
        expected_active_version: str | None = None,
    ) -> AcousticRuleVersion:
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
        parsed = [c if isinstance(c, WedgeCandidate) else parse_candidate_dict(c) for c in candidates]
        rule = self._store.get_active_rule()
        if rule.rule_version != self._accumulator.rule.rule_version:
            self._propagate_version_switch(rule, reset_weights=True)

        intake_res = self._intake.ingest_batch(parsed, reference_watermark_ts=reference_watermark_ts, chamber_id=chamber_id)
        self._normalizer.normalize_intake(intake_res, rule)
        batch_buckets, batch_masked = self._reducer.reduce_candidates(intake_res.active_candidates, rule)
        merged = self._reducer.merge_shard_maps([self._buckets, batch_buckets])
        prelim = self._reducer.finalize_report(merged, rule, batch_masked + len(intake_res.masked_candidates))
        receipt = self._store.record_band_commit(
            batch_key, rule.rule_version, len(intake_res.active_candidates), len(intake_res.masked_candidates),
            intake_res.watermark_ts, prelim.digest,
            {"chamber_id": intake_res.chamber_id, "future_leaked": len(intake_res.future_leaked_ids)},
        )

        if receipt.already_committed:
            guard_rep = self._guard.evaluate_and_rank(
                intake_res.active_candidates, rule, model_weights=self._accumulator.weights, snapshots=prelim.snapshots
            )
            snap = self._accumulator.snapshot_state()
            return BatchAlignmentOutcome(
                batch_key, receipt.rule_version, True, len(intake_res.active_candidates),
                len(intake_res.masked_candidates), len(intake_res.future_leaked_ids), intake_res.watermark_ts,
                receipt.accumulator_digest, snap.step_index, snap.weights, tuple(sorted(self._quarantined_walls)),
                self._top_items(guard_rep.ranked_wedges),
            )

        self._buckets = merged
        self._total_future_blocked += len(intake_res.future_leaked_ids)
        self._total_masked += len(intake_res.masked_candidates)
        if len(self._batch_active_cache) >= 64:
            self._batch_active_cache.pop(next(iter(self._batch_active_cache)), None)
        self._batch_active_cache[batch_key] = intake_res.active_candidates

        self._accumulator.accumulate_micro_batch(intake_res.active_candidates, rule=rule)
        step_res = self._accumulator.step()
        guard_rep = self._guard.evaluate_and_rank(
            intake_res.active_candidates, rule, step_result=step_res, snapshots=prelim.snapshots
        )
        self._quarantined_walls.update(q.wall_id for q in guard_rep.quarantined_walls)
        self._store.save_checkpoint(
            f"ckpt-{rule.rule_version}-{step_res.step_index}-{batch_key}", rule.rule_version,
            step_res.step_index, step_res.weights, prelim.digest, self._quarantined_walls,
        )
        return BatchAlignmentOutcome(
            batch_key, rule.rule_version, False, len(intake_res.active_candidates),
            len(intake_res.masked_candidates), len(intake_res.future_leaked_ids), intake_res.watermark_ts,
            prelim.digest, step_res.step_index, step_res.weights, tuple(sorted(self._quarantined_walls)),
            self._top_items(guard_rep.ranked_wedges),
        )

    def retract_batch(self, batch_key: str) -> dict[str, object]:
        """Retract a previously committed late-band batch from both reducer buckets and WAL."""
        rule = self._store.get_active_rule()
        retracted = self._batch_active_cache.pop(batch_key, ())
        self._buckets = self._reducer.retract_candidates(self._buckets, retracted, rule)
        report = self._reducer.finalize_report(self._buckets, rule)
        updated = self._store.retract_band_commit(batch_key, len(retracted), report.digest)
        return {
            "batch_key": updated.batch_key, "status": updated.status,
            "retracted_count": updated.retracted_count, "accumulator_digest": updated.accumulator_digest,
        }

    def rollback_version(
        self,
        target_version: str,
        expected_current_version: str,
        reason: str = "api-rollback",
    ) -> RollbackReceipt:
        """Atomically roll back active rule in SQLite WAL and isolate stale downstream accumulators."""
        receipt = self._store.rollback_rule_version(target_version, expected_current_version, reason=reason)
        self._propagate_version_switch(self._store.get_active_rule(), reset_weights=True)
        return receipt

    def get_state_snapshot(self, chamber_id: str = "CH-01") -> dict[str, object]:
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
        }

    def get_audit_report(self, limit: int = 25) -> dict[str, object]:
        return {
            "registered_versions": [r.rule_version for r in self._store.list_rules()],
            "active_version": self._store.get_active_rule().rule_version,
            "total_masked_isolated": self._total_masked,
            "total_future_leaks_blocked": self._total_future_blocked,
            "quarantined_walls": sorted(self._quarantined_walls),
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

    def _propagate_version_switch(self, new_rule: AcousticRuleVersion, reset_weights: bool = True) -> None:
        self._accumulator.switch_version(new_rule, reset_weights=reset_weights)
        self._buckets.clear()
        self._batch_active_cache.clear()
        self._quarantined_walls.clear()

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
