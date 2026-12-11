from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


class VersionMismatchError(ValueError):
    """Raised when attempting to merge accumulators from incompatible rule versions."""


@dataclass(frozen=True, slots=True)
class ShardAccumulator:
    """Associative 24-digit Decimal shard accumulator for one (version, band, family) bucket."""

    rule_version: str
    band_hz: float
    wedge_family: str
    count: int
    weight_sum: Decimal
    anchor_impedance: Decimal
    imp_shift_sum: Decimal
    imp_shift_sq_sum: Decimal
    alpha_weighted_sum: Decimal
    cutoff_margin_sum: Decimal
    damping_weighted_sum: Decimal
    swr_weighted_sum: Decimal
    relevance_weighted_sum: Decimal

    @classmethod
    def empty(
        cls,
        rule_version: str,
        band_hz: float,
        wedge_family: str,
    ) -> ShardAccumulator:
        zero = Decimal("0")
        return cls(
            rule_version=rule_version,
            band_hz=band_hz,
            wedge_family=wedge_family,
            count=0,
            weight_sum=zero,
            anchor_impedance=zero,
            imp_shift_sum=zero,
            imp_shift_sq_sum=zero,
            alpha_weighted_sum=zero,
            cutoff_margin_sum=zero,
            damping_weighted_sum=zero,
            swr_weighted_sum=zero,
            relevance_weighted_sum=zero,
        )

    @property
    def bucket_key(self) -> tuple[str, float, str]:
        return (self.rule_version, self.band_hz, self.wedge_family)


@dataclass(frozen=True, slots=True)
class BandReductionSnapshot:
    """Finalized canonical statistics derived from a merged ShardAccumulator."""

    rule_version: str
    band_hz: float
    wedge_family: str
    count: int
    weight_sum: float
    mean_impedance: float
    variance_impedance: float
    mean_absorption: float
    mean_cutoff_margin: float
    mean_damping: float
    mean_swr: float
    composite_rank_score: float


@dataclass(frozen=True, slots=True)
class ReductionReport:
    """Complete reduction result across all active (band, family) buckets with deterministic digest."""

    rule_version: str
    snapshots: tuple[BandReductionSnapshot, ...]
    total_active: int
    total_masked_ignored: int
    digest: str
