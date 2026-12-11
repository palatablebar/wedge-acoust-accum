from __future__ import annotations

from collections import OrderedDict
import dataclasses
import hashlib
import json
import math
from typing import Iterable, Mapping

from .dto import (
    BandWindowWatermark,
    IntakePolicy,
    IntakeResult,
    MaskedExclusion,
    WedgeCandidate,
)


def _is_finite_value(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


_CANDIDATE_FIELDS = tuple(f.name for f in dataclasses.fields(WedgeCandidate))


def candidate_to_dict(cand: WedgeCandidate) -> dict[str, object]:
    """Flat field mapping of one candidate (values are immutable primitives)."""
    return {name: getattr(cand, name) for name in _CANDIDATE_FIELDS}


def candidate_content_key(cand: WedgeCandidate) -> str:
    """Serialize one candidate into a deterministic canonical content string."""
    return json.dumps(candidate_to_dict(cand), sort_keys=True, separators=(",", ":"))


def fingerprint_intake_result(intake_res: IntakeResult) -> str:
    """Compute a deterministic SHA-256 fingerprint of everything a batch contributes.

    Two submissions with the same effective content (active candidates, masked
    exclusions, and causal-fence leaks) always yield the same fingerprint,
    regardless of arrival order or duplicated records.
    """
    doc = {
        "active": [candidate_to_dict(c) for c in intake_res.active_candidates],
        "exclusions": [
            [e.candidate_id, e.wall_id, e.band_hz, e.reason] for e in intake_res.exclusions
        ],
        "future_leaked_ids": list(intake_res.future_leaked_ids),
    }
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_candidate_dict(raw: Mapping[str, object]) -> WedgeCandidate:
    """Parse an incoming JSON-compatible mapping into a typed WedgeCandidate."""
    return WedgeCandidate(
        candidate_id=str(raw["candidate_id"]),
        chamber_id=str(raw.get("chamber_id", "CH-01")),
        wall_id=str(raw.get("wall_id", "W-NORTH")),
        slot_index=int(raw.get("slot_index", 0)),
        wedge_id=str(raw.get("wedge_id", raw["candidate_id"])),
        wedge_family=str(raw.get("wedge_family", "melamine-deep")),
        band_hz=float(raw.get("band_hz", 125.0)),
        event_ts=float(raw.get("event_ts", 0.0)),
        impedance_rayl=float(raw.get("impedance_rayl", 415.0)),
        absorption_alpha=float(raw.get("absorption_alpha", 0.96)),
        cutoff_hz_measured=float(raw.get("cutoff_hz_measured", 100.0)),
        cavity_damping=float(raw.get("cavity_damping", 0.85)),
        standing_wave_ratio=float(raw.get("standing_wave_ratio", 1.08)),
        target_relevance=float(raw.get("target_relevance", 0.5)),
        sample_weight=float(raw.get("sample_weight", 1.0)),
        is_maintenance_wall=bool(raw.get("is_maintenance_wall", False)),
        is_empty_slot=bool(raw.get("is_empty_slot", False)),
        is_padding=bool(raw.get("is_padding", False)),
        raw_logit=float(raw.get("raw_logit", 0.0)),
    )


class ChamberBandIntakeService:
    """Validates causal watermarks, isolates masked slots, and enforces canonical order."""

    def __init__(self, policy: IntakePolicy | None = None) -> None:
        self._policy = policy or IntakePolicy()
        self._watermarks: OrderedDict[str, BandWindowWatermark] = OrderedDict()

    @property
    def policy(self) -> IntakePolicy:
        return self._policy

    def get_watermark(self, chamber_id: str) -> BandWindowWatermark | None:
        return self._watermarks.get(chamber_id)

    def register_watermark(self, chamber_id: str, watermark_ts: float) -> BandWindowWatermark:
        """Advance chamber causal watermark monotonically without allowing regression."""
        existing = self._watermarks.get(chamber_id)
        if existing is not None:
            next_ts = max(existing.watermark_ts, float(watermark_ts))
            updated = BandWindowWatermark(
                chamber_id=chamber_id,
                watermark_ts=next_ts,
                accepted_total=existing.accepted_total,
                future_blocked_total=existing.future_blocked_total,
            )
            self._watermarks.move_to_end(chamber_id)
            self._watermarks[chamber_id] = updated
            return updated

        self._evict_if_full()
        created = BandWindowWatermark(
            chamber_id=chamber_id,
            watermark_ts=float(watermark_ts),
            accepted_total=0,
            future_blocked_total=0,
        )
        self._watermarks[chamber_id] = created
        return created

    def ingest_batch(
        self,
        candidates: Iterable[WedgeCandidate],
        reference_watermark_ts: float | None = None,
        chamber_id: str = "CH-01",
    ) -> IntakeResult:
        """Apply causal fence, mask inactive slots, dedupe repeats, and sort deterministically."""
        items, duplicate_exclusions = self._dedupe_candidates(list(candidates))
        if items and chamber_id == "CH-01":
            chamber_id = items[0].chamber_id

        watermark_state = self._resolve_watermark(chamber_id, items, reference_watermark_ts)
        fence_ts = watermark_state.watermark_ts + self._policy.max_future_skew_s

        active: list[WedgeCandidate] = []
        masked: list[WedgeCandidate] = []
        exclusions: list[MaskedExclusion] = []
        future_leaked: list[str] = []

        for item in items:
            if not _is_finite_value(item.event_ts):
                masked.append(item)
                exclusions.append(
                    MaskedExclusion(
                        candidate_id=item.candidate_id,
                        wall_id=item.wall_id,
                        band_hz=item.band_hz,
                        reason="non_finite_timestamp",
                    )
                )
                continue

            if item.event_ts > fence_ts:
                future_leaked.append(item.candidate_id)
                exclusions.append(
                    MaskedExclusion(
                        candidate_id=item.candidate_id,
                        wall_id=item.wall_id,
                        band_hz=item.band_hz,
                        reason="causal_watermark_future_leak",
                    )
                )
                continue

            mask_reason = self._classify_mask_reason(item)
            if mask_reason is not None:
                masked.append(item)
                exclusions.append(
                    MaskedExclusion(
                        candidate_id=item.candidate_id,
                        wall_id=item.wall_id,
                        band_hz=item.band_hz,
                        reason=mask_reason,
                    )
                )
                continue

            active.append(item)

        active.sort(key=lambda c: c.canonical_sort_key())
        masked.sort(key=lambda c: c.canonical_sort_key())
        future_leaked.sort()
        exclusions.extend(duplicate_exclusions)
        exclusions.sort(key=lambda e: (e.reason, e.band_hz, e.wall_id, e.candidate_id))

        band_counts: dict[float, int] = {}
        for item in active:
            band_counts[item.band_hz] = band_counts.get(item.band_hz, 0) + 1

        self._update_watermark_counters(
            chamber_id=chamber_id,
            watermark_ts=watermark_state.watermark_ts,
            accepted_delta=len(active),
            future_delta=len(future_leaked),
        )

        return IntakeResult(
            chamber_id=chamber_id,
            watermark_ts=watermark_state.watermark_ts,
            active_candidates=tuple(active),
            masked_candidates=tuple(masked),
            exclusions=tuple(exclusions),
            future_leaked_ids=tuple(future_leaked),
            band_counts=band_counts,
            duplicate_candidates=len(duplicate_exclusions),
        )

    @staticmethod
    def _dedupe_candidates(items: list[WedgeCandidate]) -> tuple[list[WedgeCandidate], list[MaskedExclusion]]:
        """Keep exactly one record per candidate_id, chosen deterministically.

        Retries and concurrent uploads may repeat the same candidate. Within
        each duplicate group the survivor is the smallest record under
        (canonical_sort_key, content_key), so the choice never depends on
        arrival order; repeats are excluded with reason ``duplicate_candidate``
        and never counted twice downstream. Groups without duplicates skip all
        key computation so the common path stays allocation-free.
        """
        if not items:
            return items, []
        groups: dict[str, list[WedgeCandidate]] = {}
        for item in items:
            groups.setdefault(item.candidate_id, []).append(item)
        if all(len(group) == 1 for group in groups.values()):
            return items, []
        deduped: list[WedgeCandidate] = []
        duplicates: list[MaskedExclusion] = []
        for group in groups.values():
            if len(group) == 1:
                deduped.append(group[0])
                continue
            ordered = sorted(group, key=lambda c: (c.canonical_sort_key(), candidate_content_key(c)))
            deduped.append(ordered[0])
            for item in ordered[1:]:
                duplicates.append(
                    MaskedExclusion(
                        candidate_id=item.candidate_id,
                        wall_id=item.wall_id,
                        band_hz=item.band_hz,
                        reason="duplicate_candidate",
                    )
                )
        return deduped, duplicates

    def _resolve_watermark(
        self,
        chamber_id: str,
        items: list[WedgeCandidate],
        reference_watermark_ts: float | None,
    ) -> BandWindowWatermark:
        if reference_watermark_ts is not None:
            return self.register_watermark(chamber_id, reference_watermark_ts)
        existing = self._watermarks.get(chamber_id)
        if existing is not None:
            return existing
        finite_ts = [c.event_ts for c in items if _is_finite_value(c.event_ts)]
        inferred = max(finite_ts) if finite_ts else 0.0
        return self.register_watermark(chamber_id, inferred)

    def _classify_mask_reason(self, item: WedgeCandidate) -> str | None:
        if item.is_padding:
            return "padding_slot"
        if item.is_empty_slot:
            return "empty_slot"
        if item.is_maintenance_wall:
            return "maintenance_wall"
        numeric_fields = (
            item.band_hz,
            item.impedance_rayl,
            item.absorption_alpha,
            item.cutoff_hz_measured,
            item.cavity_damping,
            item.standing_wave_ratio,
            item.sample_weight,
            item.raw_logit,
        )
        if not all(_is_finite_value(v) for v in numeric_fields):
            return "non_finite_metric"
        if item.impedance_rayl <= self._policy.sentinel_floor:
            return "sentinel_impedance"
        if item.absorption_alpha < self._policy.min_alpha or item.absorption_alpha > self._policy.max_alpha:
            return "out_of_range_absorption"
        if not self._policy.allow_negative_weight and item.sample_weight <= 0.0:
            return "non_positive_weight"
        return None

    def _update_watermark_counters(
        self,
        chamber_id: str,
        watermark_ts: float,
        accepted_delta: int,
        future_delta: int,
    ) -> None:
        existing = self._watermarks.get(chamber_id)
        acc_total = (existing.accepted_total if existing else 0) + accepted_delta
        fut_total = (existing.future_blocked_total if existing else 0) + future_delta
        self._watermarks[chamber_id] = BandWindowWatermark(
            chamber_id=chamber_id,
            watermark_ts=watermark_ts,
            accepted_total=acc_total,
            future_blocked_total=fut_total,
        )
        self._watermarks.move_to_end(chamber_id)

    def _evict_if_full(self) -> None:
        while len(self._watermarks) >= self._policy.max_chambers:
            self._watermarks.popitem(last=False)
