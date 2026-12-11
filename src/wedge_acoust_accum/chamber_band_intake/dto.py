from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class WedgeCandidate:
    """Single acoustic wedge candidate measurement inside an anechoic chamber band."""

    candidate_id: str
    chamber_id: str
    wall_id: str
    slot_index: int
    wedge_id: str
    wedge_family: str
    band_hz: float
    event_ts: float
    impedance_rayl: float
    absorption_alpha: float
    cutoff_hz_measured: float
    cavity_damping: float
    standing_wave_ratio: float
    target_relevance: float = 0.0
    sample_weight: float = 1.0
    is_maintenance_wall: bool = False
    is_empty_slot: bool = False
    is_padding: bool = False
    raw_logit: float = 0.0

    def canonical_sort_key(self) -> tuple[float, str, int, str, float, str]:
        return (
            self.band_hz,
            self.wall_id,
            self.slot_index,
            self.wedge_id,
            self.event_ts,
            self.candidate_id,
        )


@dataclass(frozen=True, slots=True)
class IntakePolicy:
    """Causal watermark and masking boundaries for band candidate intake."""

    max_future_skew_s: float = 0.0
    sentinel_floor: float = -9999.0
    min_alpha: float = 0.0
    max_alpha: float = 1.0
    max_chambers: int = 256
    allow_negative_weight: bool = False


@dataclass(frozen=True, slots=True)
class MaskedExclusion:
    """Audit entry explaining why a candidate was excluded or masked to zero."""

    candidate_id: str
    wall_id: str
    band_hz: float
    reason: str


@dataclass(frozen=True, slots=True)
class BandWindowWatermark:
    """Monotonic causal watermark tracked per anechoic chamber."""

    chamber_id: str
    watermark_ts: float
    accepted_total: int
    future_blocked_total: int


@dataclass(frozen=True, slots=True)
class IntakeResult:
    """Canonicalized candidate stream split into active and zero-contribution masked views."""

    chamber_id: str
    watermark_ts: float
    active_candidates: tuple[WedgeCandidate, ...]
    masked_candidates: tuple[WedgeCandidate, ...]
    exclusions: tuple[MaskedExclusion, ...]
    future_leaked_ids: tuple[str, ...]
    band_counts: dict[float, int] = field(default_factory=dict)
    duplicate_candidates: int = 0

    @property
    def total_received(self) -> int:
        return (
            len(self.active_candidates)
            + len(self.masked_candidates)
            + len(self.future_leaked_ids)
            + self.duplicate_candidates
        )
