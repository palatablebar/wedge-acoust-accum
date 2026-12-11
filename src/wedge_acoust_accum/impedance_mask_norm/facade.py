from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Iterable

from ..acoustic_ver_wal.dto import AcousticRuleVersion
from ..chamber_band_intake.dto import IntakeResult, WedgeCandidate
from .dto import BandNormStats, NormalizationSummary, NormalizedWedgeRecord

_DECIMAL_PREC = 28
_QUANT = Decimal("1e-16")


def _to_dec(value: float) -> Decimal:
    return Decimal(str(value))


def _q(value: Decimal, quant: Decimal = _QUANT) -> Decimal:
    if value.is_zero():
        return Decimal("0")
    if value.adjusted() > 16:
        return value
    with localcontext() as ctx:
        ctx.prec = 40
        return value.quantize(quant)


class ImpedanceMaskNormalizer:
    """Centers high-baseline impedance and absorption per band with zero-variance & empty guards."""

    def __init__(self, precision: int = _DECIMAL_PREC) -> None:
        self._precision = precision

    def normalize_intake(
        self,
        intake: IntakeResult,
        rule: AcousticRuleVersion,
    ) -> NormalizationSummary:
        """Normalize active and masked candidates from an IntakeResult under the active rule."""
        return self.normalize_candidates(
            active_candidates=intake.active_candidates,
            masked_candidates=intake.masked_candidates,
            rule=rule,
        )

    def normalize_candidates(
        self,
        active_candidates: Iterable[WedgeCandidate],
        masked_candidates: Iterable[WedgeCandidate],
        rule: AcousticRuleVersion,
    ) -> NormalizationSummary:
        """Compute shifted-center moments per band without catastrophic cancellation."""
        active_list = sorted(active_candidates, key=lambda c: c.canonical_sort_key())
        masked_list = sorted(masked_candidates, key=lambda c: c.canonical_sort_key())

        by_band_active: dict[float, list[WedgeCandidate]] = {}
        by_band_masked: dict[float, list[WedgeCandidate]] = {}

        for cand in active_list:
            by_band_active.setdefault(cand.band_hz, []).append(cand)
        for cand in masked_list:
            by_band_masked.setdefault(cand.band_hz, []).append(cand)

        all_bands = sorted(set(by_band_active.keys()) | set(by_band_masked.keys()))
        band_stats: dict[float, BandNormStats] = {}
        zero_var_bands: list[float] = []
        empty_bands: list[float] = []
        normalized_records: list[NormalizedWedgeRecord] = []

        with localcontext() as ctx:
            ctx.prec = self._precision
            scale_floor = _to_dec(max(rule.scale_floor, 1e-15))
            var_floor = scale_floor * scale_floor
            baseline_offset = _to_dec(rule.baseline_offset_rayl)
            cutoff_target = _to_dec(max(rule.cutoff_hz, 1.0))

            for band_hz in all_bands:
                band_active = by_band_active.get(band_hz, [])
                band_masked = by_band_masked.get(band_hz, [])
                stats = self._compute_band_stats(
                    band_hz=band_hz,
                    active_items=band_active,
                    masked_count=len(band_masked),
                    rule_version=rule.rule_version,
                    baseline_offset=baseline_offset,
                    var_floor=var_floor,
                )
                band_stats[band_hz] = stats
                if stats.empty_bucket:
                    empty_bands.append(band_hz)
                if stats.zero_variance_guarded:
                    zero_var_bands.append(band_hz)

                for cand in band_active:
                    normalized_records.append(
                        self._normalize_active_record(
                            cand=cand,
                            stats=stats,
                            baseline_offset=baseline_offset,
                            cutoff_target=cutoff_target,
                        )
                    )
                for cand in band_masked:
                    normalized_records.append(
                        self._build_masked_record(cand=cand, rule_version=rule.rule_version)
                    )

        return NormalizationSummary(
            rule_version=rule.rule_version,
            records=tuple(normalized_records),
            band_stats=band_stats,
            active_count=len(active_list),
            masked_count=len(masked_list),
            zero_variance_bands=tuple(zero_var_bands),
            empty_bands=tuple(empty_bands),
        )

    def _compute_band_stats(
        self,
        band_hz: float,
        active_items: list[WedgeCandidate],
        masked_count: int,
        rule_version: str,
        baseline_offset: Decimal,
        var_floor: Decimal,
    ) -> BandNormStats:
        if not active_items:
            zero = Decimal("0")
            return BandNormStats(
                rule_version=rule_version,
                band_hz=band_hz,
                active_count=0,
                masked_count=masked_count,
                anchor_impedance=zero,
                mean_impedance=zero,
                std_impedance=zero,
                mean_absorption=zero,
                std_absorption=zero,
                zero_variance_guarded=True,
                empty_bucket=True,
            )

        n_dec = Decimal(len(active_items))
        anchor_imp = _to_dec(active_items[0].impedance_rayl) - baseline_offset
        anchor_alpha = _to_dec(active_items[0].absorption_alpha)

        imp_deltas = [
            (_to_dec(c.impedance_rayl) - baseline_offset) - anchor_imp for c in active_items
        ]
        alpha_deltas = [_to_dec(c.absorption_alpha) - anchor_alpha for c in active_items]

        mean_imp_delta = sum(imp_deltas, Decimal("0")) / n_dec
        mean_alpha_delta = sum(alpha_deltas, Decimal("0")) / n_dec

        imp_sq_sum = sum(
            (d - mean_imp_delta) * (d - mean_imp_delta) for d in imp_deltas
        )
        alpha_sq_sum = sum(
            (d - mean_alpha_delta) * (d - mean_alpha_delta) for d in alpha_deltas
        )

        var_imp = imp_sq_sum / n_dec
        var_alpha = alpha_sq_sum / n_dec

        imp_zero_var = var_imp <= var_floor
        alpha_zero_var = var_alpha <= var_floor

        std_imp = Decimal("0") if imp_zero_var else var_imp.sqrt()
        std_alpha = Decimal("0") if alpha_zero_var else var_alpha.sqrt()

        return BandNormStats(
            rule_version=rule_version,
            band_hz=band_hz,
            active_count=len(active_items),
            masked_count=masked_count,
            anchor_impedance=_q(anchor_imp),
            mean_impedance=_q(anchor_imp + mean_imp_delta),
            std_impedance=_q(std_imp),
            mean_absorption=_q(anchor_alpha + mean_alpha_delta),
            std_absorption=_q(std_alpha),
            zero_variance_guarded=imp_zero_var or alpha_zero_var,
            empty_bucket=False,
        )

    def _normalize_active_record(
        self,
        cand: WedgeCandidate,
        stats: BandNormStats,
        baseline_offset: Decimal,
        cutoff_target: Decimal,
    ) -> NormalizedWedgeRecord:
        centered_imp = (_to_dec(cand.impedance_rayl) - baseline_offset) - stats.mean_impedance
        if stats.std_impedance > Decimal("0"):
            norm_imp = centered_imp / stats.std_impedance
        else:
            norm_imp = Decimal("0")

        centered_alpha = _to_dec(cand.absorption_alpha) - stats.mean_absorption
        if stats.std_absorption > Decimal("0"):
            norm_alpha = centered_alpha / stats.std_absorption
        else:
            norm_alpha = Decimal("0")

        cutoff_margin = (cutoff_target - _to_dec(cand.cutoff_hz_measured)) / cutoff_target

        return NormalizedWedgeRecord(
            candidate_id=cand.candidate_id,
            chamber_id=cand.chamber_id,
            wall_id=cand.wall_id,
            slot_index=cand.slot_index,
            wedge_id=cand.wedge_id,
            wedge_family=cand.wedge_family,
            band_hz=cand.band_hz,
            event_ts=cand.event_ts,
            rule_version=stats.rule_version,
            active=True,
            mask_weight=_q(_to_dec(cand.sample_weight)),
            centered_impedance=_q(centered_imp),
            norm_impedance=_q(norm_imp),
            norm_absorption=_q(norm_alpha),
            cutoff_margin=_q(cutoff_margin),
            cavity_damping=_q(_to_dec(cand.cavity_damping)),
            standing_wave_ratio=_q(_to_dec(cand.standing_wave_ratio)),
            target_relevance=_q(_to_dec(cand.target_relevance)),
            raw_logit=float(cand.raw_logit),
        )

    @staticmethod
    def _build_masked_record(
        cand: WedgeCandidate,
        rule_version: str,
    ) -> NormalizedWedgeRecord:
        zero = Decimal("0")
        return NormalizedWedgeRecord(
            candidate_id=cand.candidate_id,
            chamber_id=cand.chamber_id,
            wall_id=cand.wall_id,
            slot_index=cand.slot_index,
            wedge_id=cand.wedge_id,
            wedge_family=cand.wedge_family,
            band_hz=cand.band_hz,
            event_ts=cand.event_ts,
            rule_version=rule_version,
            active=False,
            mask_weight=zero,
            centered_impedance=zero,
            norm_impedance=zero,
            norm_absorption=zero,
            cutoff_margin=zero,
            cavity_damping=zero,
            standing_wave_ratio=zero,
            target_relevance=zero,
            raw_logit=0.0,
        )
