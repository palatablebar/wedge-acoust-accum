from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class BandNormStats:
    """Shifted-center acoustic impedance and absorption statistics for one frequency band."""

    rule_version: str
    band_hz: float
    active_count: int
    masked_count: int
    anchor_impedance: Decimal
    mean_impedance: Decimal
    std_impedance: Decimal
    mean_absorption: Decimal
    std_absorption: Decimal
    zero_variance_guarded: bool
    empty_bucket: bool


@dataclass(frozen=True, slots=True)
class NormalizedWedgeRecord:
    """Normalized acoustic candidate with strict zero-contribution mask flag."""

    candidate_id: str
    chamber_id: str
    wall_id: str
    slot_index: int
    wedge_id: str
    wedge_family: str
    band_hz: float
    event_ts: float
    rule_version: str
    active: bool
    mask_weight: Decimal
    centered_impedance: Decimal
    norm_impedance: Decimal
    norm_absorption: Decimal
    cutoff_margin: Decimal
    cavity_damping: Decimal
    standing_wave_ratio: Decimal
    target_relevance: Decimal
    raw_logit: float


@dataclass(frozen=True, slots=True)
class NormalizationSummary:
    """Batch normalization output containing per-band stats and normalized records."""

    rule_version: str
    records: tuple[NormalizedWedgeRecord, ...]
    band_stats: dict[float, BandNormStats]
    active_count: int
    masked_count: int
    zero_variance_bands: tuple[float, ...]
    empty_bands: tuple[float, ...]
