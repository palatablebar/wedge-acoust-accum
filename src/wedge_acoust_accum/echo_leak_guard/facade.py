from __future__ import annotations

import math
import statistics
from typing import Iterable, Sequence

from ..acoustic_ver_wal.dto import AcousticRuleVersion
from ..chamber_band_intake.dto import WedgeCandidate
from ..cutoff_score_accum.dto import GradientStepResult
from ..wedge_rank_reducer.dto import BandReductionSnapshot
from .dto import (
    EchoGuardReport,
    QuarantinedWall,
    WallLeakTelemetry,
    WedgeRankingItem,
)


def compute_shifted_weights(
    scores: Sequence[float],
    active_mask: Sequence[bool],
    temperature: float = 1.0,
) -> tuple[float, ...]:
    """Compute overflow/underflow-safe max-shifted exponential weights with zero-mask isolation."""
    if len(scores) != len(active_mask):
        raise ValueError("scores and active_mask lengths must match")
    if not scores:
        return ()

    temp = max(float(temperature), 1e-6)
    active_indices = [i for i, flag in enumerate(active_mask) if flag and math.isfinite(scores[i])]
    if not active_indices:
        return tuple(0.0 for _ in scores)

    max_score = max(scores[i] for i in active_indices)
    exps: list[float] = [0.0] * len(scores)
    total = 0.0
    for i in active_indices:
        shifted = (scores[i] - max_score) / temp
        if shifted < -700.0:
            val = 0.0
        else:
            val = math.exp(shifted)
        exps[i] = val
        total += val

    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(active_indices)
        return tuple(uniform if i in active_indices else 0.0 for i in range(len(scores)))

    return tuple(v / total if active_mask[i] else 0.0 for i, v in enumerate(exps))


class EchoLeakGuardService:
    """Monitors low-frequency standing-wave leak drift, quarantines outlier walls, and ranks wedges."""

    def __init__(self, hard_leak_ceiling: float = 1.65) -> None:
        self._hard_leak_ceiling = hard_leak_ceiling

    def evaluate_and_rank(
        self,
        candidates: Iterable[WedgeCandidate],
        rule: AcousticRuleVersion,
        model_weights: tuple[float, float, float, float] | None = None,
        step_result: GradientStepResult | None = None,
        snapshots: Sequence[BandReductionSnapshot] | None = None,
    ) -> EchoGuardReport:
        """Screen walls for low-frequency echo leak, quarantine outliers, and emit stable rankings."""
        items = list(candidates)
        weights = (
            step_result.weights
            if step_result is not None
            else (model_weights or (0.35, 0.40, 0.15, 0.10))
        )

        wall_telemetry, quarantined = self._detect_wall_leaks(items, rule)
        quarantined_ids = {q.wall_id for q in quarantined}
        snapshot_bonus = {
            (s.band_hz, s.wedge_family): s.composite_rank_score
            for s in (snapshots or ())
        }

        raw_scores: list[float] = []
        active_flags: list[bool] = []
        for cand in items:
            is_valid = (
                not cand.is_padding
                and not cand.is_empty_slot
                and not cand.is_maintenance_wall
                and cand.sample_weight > 0.0
                and cand.wall_id not in quarantined_ids
            )
            score = self._score_candidate(cand, rule, weights, snapshot_bonus) if is_valid else 0.0
            raw_scores.append(score)
            active_flags.append(is_valid)

        norm_weights = compute_shifted_weights(
            scores=raw_scores,
            active_mask=active_flags,
            temperature=rule.weight_temperature,
        )

        paired = list(zip(items, raw_scores, norm_weights, active_flags))
        paired.sort(
            key=lambda row: (
                0 if row[3] else 1,
                -row[2],
                -row[1],
                row[0].wedge_id,
                row[0].band_hz,
                row[0].candidate_id,
            )
        )

        ranked: list[WedgeRankingItem] = []
        rank_cursor = 0
        for cand, score, nweight, is_active in paired:
            if is_active:
                rank_cursor += 1
                item_rank = rank_cursor
            else:
                item_rank = 0
            ranked.append(
                WedgeRankingItem(
                    rank=item_rank,
                    candidate_id=cand.candidate_id,
                    wedge_id=cand.wedge_id,
                    wall_id=cand.wall_id,
                    band_hz=cand.band_hz,
                    combined_score=round(score, 12),
                    normalized_weight=nweight,
                    active=is_active,
                )
            )

        active_scores = [s for s, flag in zip(raw_scores, active_flags) if flag]
        max_raw = max(active_scores) if active_scores else 0.0
        min_raw = min(active_scores) if active_scores else 0.0

        return EchoGuardReport(
            rule_version=rule.rule_version,
            ranked_wedges=tuple(ranked),
            wall_telemetry=tuple(wall_telemetry),
            quarantined_walls=tuple(quarantined),
            weight_sum=sum(norm_weights),
            max_raw_score=max_raw,
            min_raw_score=min_raw,
        )

    def _detect_wall_leaks(
        self,
        items: list[WedgeCandidate],
        rule: AcousticRuleVersion,
    ) -> tuple[list[WallLeakTelemetry], list[QuarantinedWall]]:
        wall_groups: dict[str, list[WedgeCandidate]] = {}
        for cand in items:
            if cand.is_padding or cand.is_empty_slot or cand.is_maintenance_wall:
                continue
            wall_groups.setdefault(cand.wall_id, []).append(cand)

        if not wall_groups:
            return [], []

        low_band_cutoff = rule.cutoff_hz * 1.5
        raw_metrics: list[tuple[str, int, float, float, float]] = []
        for wall_id in sorted(wall_groups.keys()):
            group = wall_groups[wall_id]
            mean_swr = sum(c.standing_wave_ratio for c in group) / len(group)
            low_items = [c for c in group if c.band_hz <= low_band_cutoff]
            alpha_pool = low_items if low_items else group
            mean_low_alpha = sum(c.absorption_alpha for c in alpha_pool) / len(alpha_pool)
            leak_index = mean_swr + max(0.0, 0.95 - mean_low_alpha) * 4.0
            raw_metrics.append((wall_id, len(group), mean_swr, mean_low_alpha, leak_index))

        leak_values = [m[4] for m in raw_metrics]
        med = statistics.median(leak_values)
        abs_devs = [abs(v - med) for v in leak_values]
        mad = statistics.median(abs_devs)
        if mad > 1e-9:
            scale = 1.4826 * mad
        elif len(leak_values) > 1:
            scale = statistics.pstdev(leak_values)
        else:
            scale = 0.0

        telemetry: list[WallLeakTelemetry] = []
        quarantined: list[QuarantinedWall] = []

        for wall_id, cnt, mean_swr, mean_low_alpha, leak_index in raw_metrics:
            z_score = (leak_index - med) / scale if scale > 1e-9 else 0.0
            is_outlier = (
                z_score > rule.leak_z_threshold
                or leak_index > self._hard_leak_ceiling
            )
            telemetry.append(
                WallLeakTelemetry(
                    wall_id=wall_id,
                    sample_count=cnt,
                    mean_swr=round(mean_swr, 6),
                    mean_low_band_alpha=round(mean_low_alpha, 6),
                    leak_index=round(leak_index, 6),
                    robust_z_score=round(z_score, 6),
                    is_quarantined=is_outlier,
                )
            )
            if is_outlier:
                reason = (
                    "hard_leak_ceiling_exceeded"
                    if leak_index > self._hard_leak_ceiling
                    else "robust_drift_z_threshold_exceeded"
                )
                quarantined.append(
                    QuarantinedWall(
                        wall_id=wall_id,
                        rule_version=rule.rule_version,
                        leak_index=round(leak_index, 6),
                        robust_z_score=round(z_score, 6),
                        reason=reason,
                    )
                )

        return telemetry, quarantined

    @staticmethod
    def _score_candidate(
        cand: WedgeCandidate,
        rule: AcousticRuleVersion,
        weights: tuple[float, float, float, float],
        snapshot_bonus: dict[tuple[float, str], float],
    ) -> float:
        imp_centered = cand.impedance_rayl - rule.baseline_offset_rayl
        imp_match = -abs(imp_centered - rule.target_impedance_rayl) / (abs(rule.target_impedance_rayl) + 1.0)
        cutoff_ref = max(rule.cutoff_hz, 1.0)
        cutoff_margin = (cutoff_ref - cand.cutoff_hz_measured) / cutoff_ref
        damping_net = cand.cavity_damping - 0.1 * max(0.0, cand.standing_wave_ratio - 1.0)
        linear = (
            weights[0] * imp_match
            + weights[1] * cand.absorption_alpha
            + weights[2] * cutoff_margin
            + weights[3] * damping_net
        )
        bonus = snapshot_bonus.get((cand.band_hz, cand.wedge_family), 0.0)
        return linear + 0.05 * bonus + cand.raw_logit
