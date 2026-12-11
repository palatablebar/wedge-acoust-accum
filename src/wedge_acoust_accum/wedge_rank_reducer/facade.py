from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Iterable, Mapping

from ..acoustic_ver_wal.dto import AcousticRuleVersion
from ..chamber_band_intake.dto import WedgeCandidate
from ..impedance_mask_norm.dto import NormalizedWedgeRecord
from .dto import BandReductionSnapshot, ReductionReport, ShardAccumulator, VersionMismatchError

_WORK_PREC = 28
_OUT_QUANT = Decimal("1e-16")
_DIGEST_QUANT = Decimal("1e-12")


def _dec(value: float | Decimal) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _safe_q(value: Decimal, quant: Decimal) -> Decimal:
    if value.adjusted() > 16 and not value.is_zero():
        return value
    with localcontext() as ctx:
        ctx.prec = 40
        q = value.quantize(quant)
        return Decimal("0").quantize(quant) if q.is_zero() else q


def _is_candidate_active(cand: WedgeCandidate) -> bool:
    return not (cand.is_padding or cand.is_empty_slot or cand.is_maintenance_wall) and cand.sample_weight > 0.0


class WedgeRankReducer:
    """Order-invariant, batch-size-invariant acoustic shard reducer with late retraction."""

    def __init__(self, work_precision: int = _WORK_PREC) -> None:
        self._prec = work_precision

    def reduce_candidates(
        self,
        candidates: Iterable[WedgeCandidate],
        rule: AcousticRuleVersion,
    ) -> tuple[dict[tuple[str, float, str], ShardAccumulator], int]:
        """Fold raw or canonicalized candidates into associative shard accumulators."""
        buckets: dict[tuple[str, float, str], ShardAccumulator] = {}
        masked_ignored = 0
        with localcontext() as ctx:
            ctx.prec = self._prec
            cutoff_target = _dec(max(rule.cutoff_hz, 1.0))
            baseline_offset = _dec(rule.baseline_offset_rayl)
            for cand in candidates:
                if not _is_candidate_active(cand):
                    masked_ignored += 1
                    continue
                single = self._single_accumulator(cand, rule.rule_version, baseline_offset, cutoff_target)
                key = single.bucket_key
                buckets[key] = self.merge_accumulators(buckets[key], single) if key in buckets else single
        return buckets, masked_ignored

    def reduce_normalized(
        self,
        records: Iterable[NormalizedWedgeRecord],
        rule: AcousticRuleVersion,
    ) -> tuple[dict[tuple[str, float, str], ShardAccumulator], int]:
        """Fold normalized wedge records while strictly ignoring inactive masked entries."""
        buckets: dict[tuple[str, float, str], ShardAccumulator] = {}
        masked_ignored = 0
        with localcontext() as ctx:
            ctx.prec = self._prec
            for rec in records:
                if not rec.active or rec.mask_weight <= Decimal("0"):
                    masked_ignored += 1
                    continue
                if rec.rule_version != rule.rule_version:
                    raise VersionMismatchError(f"Record version {rec.rule_version} != active rule {rule.rule_version}")
                w = rec.mask_weight
                single = ShardAccumulator(
                    rec.rule_version, rec.band_hz, rec.wedge_family, 1, w, rec.centered_impedance,
                    Decimal("0"), Decimal("0"), w * rec.norm_absorption, w * rec.cutoff_margin,
                    w * rec.cavity_damping, w * rec.standing_wave_ratio, w * rec.target_relevance,
                )
                key = single.bucket_key
                buckets[key] = self.merge_accumulators(buckets[key], single) if key in buckets else single
        return buckets, masked_ignored

    def merge_accumulators(self, left: ShardAccumulator, right: ShardAccumulator) -> ShardAccumulator:
        """Merge two accumulators for the same (rule_version, band_hz, wedge_family) deterministically."""
        if left.bucket_key != right.bucket_key:
            raise VersionMismatchError(f"Cannot merge incompatible buckets: {left.bucket_key} vs {right.bucket_key}")
        if left.count == 0:
            return right
        if right.count == 0:
            return left
        with localcontext() as ctx:
            ctx.prec = self._prec
            anchor = min(left.anchor_impedance, right.anchor_impedance)
            l_s1, l_s2 = self._rebase_moments(left, anchor)
            r_s1, r_s2 = self._rebase_moments(right, anchor)
            return ShardAccumulator(
                left.rule_version, left.band_hz, left.wedge_family, left.count + right.count,
                left.weight_sum + right.weight_sum, anchor, l_s1 + r_s1, l_s2 + r_s2,
                left.alpha_weighted_sum + right.alpha_weighted_sum,
                left.cutoff_margin_sum + right.cutoff_margin_sum,
                left.damping_weighted_sum + right.damping_weighted_sum,
                left.swr_weighted_sum + right.swr_weighted_sum,
                left.relevance_weighted_sum + right.relevance_weighted_sum,
            )

    def merge_shard_maps(
        self,
        shard_maps: Iterable[Mapping[tuple[str, float, str], ShardAccumulator]],
    ) -> dict[tuple[str, float, str], ShardAccumulator]:
        """Combine an arbitrary number of shard accumulator dictionaries."""
        merged: dict[tuple[str, float, str], ShardAccumulator] = {}
        for shard in shard_maps:
            for key, acc in shard.items():
                merged[key] = self.merge_accumulators(merged[key], acc) if key in merged else acc
        return merged

    def retract_candidates(
        self,
        base_buckets: Mapping[tuple[str, float, str], ShardAccumulator],
        retracted_candidates: Iterable[WedgeCandidate],
        rule: AcousticRuleVersion,
    ) -> dict[tuple[str, float, str], ShardAccumulator]:
        """Subtract late-retracted band candidates cleanly without mutating base buckets."""
        result = dict(base_buckets)
        with localcontext() as ctx:
            ctx.prec = self._prec
            cutoff_target = _dec(max(rule.cutoff_hz, 1.0))
            baseline_offset = _dec(rule.baseline_offset_rayl)
            for cand in retracted_candidates:
                if not _is_candidate_active(cand):
                    continue
                key = (rule.rule_version, cand.band_hz, cand.wedge_family)
                acc = result.get(key)
                if acc is None or acc.count <= 0:
                    continue
                next_count = acc.count - 1
                w = _dec(cand.sample_weight)
                next_weight = acc.weight_sum - w
                if next_count <= 0 or next_weight <= Decimal("1e-15"):
                    result.pop(key, None)
                    continue
                d = (_dec(cand.impedance_rayl) - baseline_offset) - acc.anchor_impedance
                next_s2 = max(Decimal("0"), acc.imp_shift_sq_sum - w * d * d)
                cutoff_margin = (cutoff_target - _dec(cand.cutoff_hz_measured)) / cutoff_target
                result[key] = ShardAccumulator(
                    acc.rule_version, acc.band_hz, acc.wedge_family, next_count, next_weight,
                    acc.anchor_impedance, acc.imp_shift_sum - w * d, next_s2,
                    acc.alpha_weighted_sum - w * _dec(cand.absorption_alpha),
                    acc.cutoff_margin_sum - w * cutoff_margin,
                    acc.damping_weighted_sum - w * _dec(cand.cavity_damping),
                    acc.swr_weighted_sum - w * _dec(cand.standing_wave_ratio),
                    acc.relevance_weighted_sum - w * _dec(cand.target_relevance),
                )
        return result

    def finalize_report(
        self,
        buckets: Mapping[tuple[str, float, str], ShardAccumulator],
        rule: AcousticRuleVersion,
        total_masked_ignored: int = 0,
    ) -> ReductionReport:
        """Produce canonical BandReductionSnapshots and a deterministic SHA-256 digest."""
        snapshots: list[BandReductionSnapshot] = []
        digest_lines: list[str] = [f"ver={rule.rule_version}"]
        total_active = 0
        with localcontext() as ctx:
            ctx.prec = self._prec
            target_imp = _dec(rule.target_impedance_rayl)
            for key in sorted(buckets.keys()):
                acc = buckets[key]
                if acc.count <= 0 or acc.weight_sum <= Decimal("0"):
                    continue
                if acc.rule_version != rule.rule_version:
                    raise VersionMismatchError(f"Bucket version {acc.rule_version} != active rule {rule.rule_version}")
                total_active += acc.count
                mean_shift = acc.imp_shift_sum / acc.weight_sum
                mean_imp = acc.anchor_impedance + mean_shift
                var_imp = max(Decimal("0"), (acc.imp_shift_sq_sum / acc.weight_sum) - (mean_shift * mean_shift))
                mean_alpha = acc.alpha_weighted_sum / acc.weight_sum
                mean_cutoff = acc.cutoff_margin_sum / acc.weight_sum
                mean_damping = acc.damping_weighted_sum / acc.weight_sum
                mean_swr = acc.swr_weighted_sum / acc.weight_sum
                imp_penalty = abs(mean_imp - target_imp) / (abs(target_imp) + Decimal("1"))
                composite = Decimal("0.45") * mean_alpha + Decimal("0.25") * mean_cutoff + Decimal("0.20") * mean_damping - Decimal("0.10") * imp_penalty
                snapshots.append(
                    BandReductionSnapshot(
                        acc.rule_version, acc.band_hz, acc.wedge_family, acc.count,
                        float(_safe_q(acc.weight_sum, _OUT_QUANT)), float(_safe_q(mean_imp, _OUT_QUANT)),
                        float(_safe_q(var_imp, _OUT_QUANT)), float(_safe_q(mean_alpha, _OUT_QUANT)),
                        float(_safe_q(mean_cutoff, _OUT_QUANT)), float(_safe_q(mean_damping, _OUT_QUANT)),
                        float(_safe_q(mean_swr, _OUT_QUANT)), float(_safe_q(composite, _OUT_QUANT)),
                    )
                )
                digest_lines.append(
                    "|".join([
                        f"{acc.band_hz:.4f}", acc.wedge_family, str(acc.count),
                        str(_safe_q(acc.weight_sum, _DIGEST_QUANT)), str(_safe_q(mean_imp, _DIGEST_QUANT)),
                        str(_safe_q(var_imp, _DIGEST_QUANT)), str(_safe_q(mean_alpha, _DIGEST_QUANT)),
                        str(_safe_q(mean_cutoff, _DIGEST_QUANT)), str(_safe_q(composite, _DIGEST_QUANT)),
                    ])
                )
        digest = hashlib.sha256("\n".join(digest_lines).encode("utf-8")).hexdigest()
        return ReductionReport(rule.rule_version, tuple(snapshots), total_active, total_masked_ignored, digest)

    def _single_accumulator(
        self,
        cand: WedgeCandidate,
        rule_version: str,
        baseline_offset: Decimal,
        cutoff_target: Decimal,
    ) -> ShardAccumulator:
        w = _dec(cand.sample_weight)
        imp = _dec(cand.impedance_rayl) - baseline_offset
        cutoff_margin = (cutoff_target - _dec(cand.cutoff_hz_measured)) / cutoff_target
        return ShardAccumulator(
            rule_version, cand.band_hz, cand.wedge_family, 1, w, imp, Decimal("0"), Decimal("0"),
            w * _dec(cand.absorption_alpha), w * cutoff_margin, w * _dec(cand.cavity_damping),
            w * _dec(cand.standing_wave_ratio), w * _dec(cand.target_relevance),
        )

    @staticmethod
    def _rebase_moments(acc: ShardAccumulator, new_anchor: Decimal) -> tuple[Decimal, Decimal]:
        shift = acc.anchor_impedance - new_anchor
        if shift == Decimal("0"):
            return acc.imp_shift_sum, acc.imp_shift_sq_sum
        return (
            acc.imp_shift_sum + acc.weight_sum * shift,
            acc.imp_shift_sq_sum + Decimal("2") * shift * acc.imp_shift_sum + acc.weight_sum * shift * shift,
        )
