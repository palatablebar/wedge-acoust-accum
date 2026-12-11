from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WallLeakTelemetry:
    """Per-wall low-frequency standing-wave leak and reverberation drift metrics."""

    wall_id: str
    sample_count: int
    mean_swr: float
    mean_low_band_alpha: float
    leak_index: float
    robust_z_score: float
    is_quarantined: bool


@dataclass(frozen=True, slots=True)
class QuarantinedWall:
    """Record of an acoustic wall isolated due to low-frequency echo leak or drift."""

    wall_id: str
    rule_version: str
    leak_index: float
    robust_z_score: float
    reason: str


@dataclass(frozen=True, slots=True)
class WedgeRankingItem:
    """Final ranked acoustic wedge recommendation item with overflow-safe normalized weight."""

    rank: int
    candidate_id: str
    wedge_id: str
    wall_id: str
    band_hz: float
    combined_score: float
    normalized_weight: float
    active: bool


@dataclass(frozen=True, slots=True)
class EchoGuardReport:
    """Output of echo leak screening, wall quarantine, and stable weight normalization."""

    rule_version: str
    ranked_wedges: tuple[WedgeRankingItem, ...]
    wall_telemetry: tuple[WallLeakTelemetry, ...]
    quarantined_walls: tuple[QuarantinedWall, ...]
    weight_sum: float
    max_raw_score: float
    min_raw_score: float
