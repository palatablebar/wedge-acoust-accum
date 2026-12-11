from __future__ import annotations

from collections import deque
from decimal import Decimal, localcontext
from typing import Iterable

from ..acoustic_ver_wal.dto import AcousticRuleVersion
from ..chamber_band_intake.dto import WedgeCandidate
from ..wedge_rank_reducer.dto import BandReductionSnapshot
from .dto import (
    AccumulatorStateSnapshot,
    GradientStepResult,
    MicroBatchReceipt,
    VersionIsolationEvent,
)

_WORK_PREC = 28
_QUANT = Decimal("1e-16")
_DEFAULT_WEIGHTS = (Decimal("0.35"), Decimal("0.40"), Decimal("0.15"), Decimal("0.10"))


def _dec(val: float | Decimal) -> Decimal:
    return val if isinstance(val, Decimal) else Decimal(str(val))


def _qfloat(val: Decimal) -> float:
    if val.is_zero():
        return 0.0
    if val.adjusted() > 14:
        return float(val)
    with localcontext() as ctx:
        ctx.prec = 40
        return float(val.quantize(_QUANT))


def _is_active(cand: WedgeCandidate) -> bool:
    return (
        not cand.is_padding
        and not cand.is_empty_slot
        and not cand.is_maintenance_wall
        and cand.sample_weight > 0.0
    )


class CutoffScoreAccumulator:
    """Deterministic micro-batch ranking gradient accumulator with clipping, decay, and version isolation."""

    def __init__(
        self,
        rule: AcousticRuleVersion,
        initial_weights: tuple[float, float, float, float] | None = None,
        max_history: int = 64,
    ) -> None:
        self._rule = rule
        if initial_weights is not None:
            self._weights = tuple(_dec(w) for w in initial_weights)
        else:
            self._weights = _DEFAULT_WEIGHTS
        self._step_index = 0
        self._grad_sum: list[Decimal] = [Decimal("0")] * 4
        self._loss_sum = Decimal("0")
        self._pending_weight_sum = Decimal("0")
        self._pending_active = 0
        self._history: deque[GradientStepResult] = deque(maxlen=max_history)
        self._isolation_events: deque[VersionIsolationEvent] = deque(maxlen=max_history)

    @property
    def rule(self) -> AcousticRuleVersion:
        return self._rule

    @property
    def weights(self) -> tuple[float, float, float, float]:
        return tuple(_qfloat(w) for w in self._weights)

    def extract_features(
        self,
        cand: WedgeCandidate,
        rule: AcousticRuleVersion | None = None,
    ) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        """Extract deterministic 4D cutoff-matching feature vector for one candidate."""
        active_rule = rule or self._rule
        with localcontext() as ctx:
            ctx.prec = _WORK_PREC
            target_imp = _dec(active_rule.target_impedance_rayl)
            baseline = _dec(active_rule.baseline_offset_rayl)
            imp_centered = _dec(cand.impedance_rayl) - baseline
            imp_match = -abs(imp_centered - target_imp) / (abs(target_imp) + Decimal("1"))
            alpha_gain = _dec(cand.absorption_alpha)
            cutoff_ref = _dec(max(active_rule.cutoff_hz, 1.0))
            cutoff_margin = (cutoff_ref - _dec(cand.cutoff_hz_measured)) / cutoff_ref
            swr_excess = max(Decimal("0"), _dec(cand.standing_wave_ratio) - Decimal("1"))
            damping_net = _dec(cand.cavity_damping) - Decimal("0.1") * swr_excess
            return (imp_match, alpha_gain, cutoff_margin, damping_net)

    def predict_score(self, cand: WedgeCandidate) -> float:
        """Compute current linear ranking score for an active candidate."""
        if not _is_active(cand):
            return 0.0
        with localcontext() as ctx:
            ctx.prec = _WORK_PREC
            feats = self.extract_features(cand)
            score = sum(w * f for w, f in zip(self._weights, feats))
            return _qfloat(score)

    def accumulate_micro_batch(
        self,
        candidates: Iterable[WedgeCandidate],
        rule: AcousticRuleVersion | None = None,
    ) -> MicroBatchReceipt:
        """Accumulate exact unnormalized gradients over active candidates only."""
        if rule is not None and rule.rule_version != self._rule.rule_version:
            self.switch_version(rule, reset_weights=False)

        mb_active = 0
        mb_masked = 0
        mb_loss = Decimal("0")

        with localcontext() as ctx:
            ctx.prec = _WORK_PREC
            for cand in candidates:
                if not _is_active(cand):
                    mb_masked += 1
                    continue
                feats = self.extract_features(cand)
                pred = sum(w * f for w, f in zip(self._weights, feats))
                target = _dec(cand.target_relevance)
                err = pred - target
                w_sample = _dec(cand.sample_weight)
                mb_loss += w_sample * err * err
                for idx in range(4):
                    self._grad_sum[idx] += Decimal("2") * w_sample * err * feats[idx]
                self._pending_weight_sum += w_sample
                self._pending_active += 1
                mb_active += 1

            self._loss_sum += mb_loss

        return MicroBatchReceipt(
            rule_version=self._rule.rule_version,
            micro_batch_active=mb_active,
            micro_batch_masked=mb_masked,
            pending_active_total=self._pending_active,
            pending_weight_sum=_qfloat(self._pending_weight_sum),
            micro_batch_loss_sum=_qfloat(mb_loss),
        )

    def accumulate_snapshots(
        self,
        snapshots: Iterable[BandReductionSnapshot],
    ) -> MicroBatchReceipt:
        """Optional coarse-grained gradient step directly from reduced band snapshots."""
        mb_active = 0
        mb_loss = Decimal("0")
        with localcontext() as ctx:
            ctx.prec = _WORK_PREC
            target_imp = _dec(self._rule.target_impedance_rayl)
            for snap in snapshots:
                if snap.count <= 0 or snap.weight_sum <= 0.0:
                    continue
                imp_match = -abs(_dec(snap.mean_impedance) - target_imp) / (abs(target_imp) + Decimal("1"))
                swr_excess = max(Decimal("0"), _dec(snap.mean_swr) - Decimal("1"))
                feats = (
                    imp_match,
                    _dec(snap.mean_absorption),
                    _dec(snap.mean_cutoff_margin),
                    _dec(snap.mean_damping) - Decimal("0.1") * swr_excess,
                )
                pred = sum(w * f for w, f in zip(self._weights, feats))
                err = pred - _dec(snap.composite_rank_score)
                w_snap = _dec(snap.weight_sum)
                mb_loss += w_snap * err * err
                for idx in range(4):
                    self._grad_sum[idx] += Decimal("2") * w_snap * err * feats[idx]
                self._pending_weight_sum += w_snap
                self._pending_active += snap.count
                mb_active += snap.count
            self._loss_sum += mb_loss

        return MicroBatchReceipt(
            rule_version=self._rule.rule_version,
            micro_batch_active=mb_active,
            micro_batch_masked=0,
            pending_active_total=self._pending_active,
            pending_weight_sum=_qfloat(self._pending_weight_sum),
            micro_batch_loss_sum=_qfloat(mb_loss),
        )

    def step(self) -> GradientStepResult:
        """Divide accumulated gradient by active weight sum, clip L2 norm, and apply decayed update."""
        with localcontext() as ctx:
            ctx.prec = _WORK_PREC
            eff_lr = _dec(self._rule.learning_rate) * (_dec(self._rule.decay_factor) ** self._step_index)
            if self._pending_active == 0 or self._pending_weight_sum <= Decimal("0"):
                zero_grad = (0.0, 0.0, 0.0, 0.0)
                return GradientStepResult(
                    rule_version=self._rule.rule_version,
                    step_index=self._step_index,
                    effective_lr=_qfloat(eff_lr),
                    active_samples=0,
                    mean_loss=0.0,
                    raw_grad_norm=0.0,
                    clipped_grad_norm=0.0,
                    was_clipped=False,
                    applied_gradient=zero_grad,
                    weights=self.weights,
                )

            mean_grads = [g / self._pending_weight_sum for g in self._grad_sum]
            mean_loss = self._loss_sum / self._pending_weight_sum
            sq_norm = sum(g * g for g in mean_grads)
            raw_norm = sq_norm.sqrt() if sq_norm > Decimal("0") else Decimal("0")
            clip_limit = _dec(max(self._rule.grad_clip_norm, 1e-9))

            was_clipped = raw_norm > clip_limit
            if was_clipped and raw_norm > Decimal("0"):
                scale = clip_limit / raw_norm
                clipped_grads = [g * scale for g in mean_grads]
                clipped_norm = clip_limit
            else:
                clipped_grads = mean_grads
                clipped_norm = raw_norm

            self._weights = tuple(
                w - eff_lr * g for w, g in zip(self._weights, clipped_grads)
            )
            applied_active = self._pending_active
            self._step_index += 1
            self._reset_pending_buffers()

            result = GradientStepResult(
                rule_version=self._rule.rule_version,
                step_index=self._step_index,
                effective_lr=_qfloat(eff_lr),
                active_samples=applied_active,
                mean_loss=_qfloat(mean_loss),
                raw_grad_norm=_qfloat(raw_norm),
                clipped_grad_norm=_qfloat(clipped_norm),
                was_clipped=was_clipped,
                applied_gradient=tuple(_qfloat(g) for g in clipped_grads),
                weights=self.weights,
            )
            self._history.append(result)
            return result

    def switch_version(
        self,
        new_rule: AcousticRuleVersion,
        reset_weights: bool = True,
    ) -> VersionIsolationEvent:
        """Isolate stale pending micro-batch buffers when switching or rolling back rule versions."""
        prev_ver = self._rule.rule_version
        discarded = self._pending_active
        self._reset_pending_buffers()
        self._rule = new_rule
        if reset_weights:
            self._weights = _DEFAULT_WEIGHTS
            self._step_index = 0
        event = VersionIsolationEvent(
            previous_version=prev_ver,
            new_version=new_rule.rule_version,
            discarded_pending_samples=discarded,
            weights_reset=reset_weights,
        )
        self._isolation_events.append(event)
        return event

    def snapshot_state(self) -> AccumulatorStateSnapshot:
        return AccumulatorStateSnapshot(
            rule_version=self._rule.rule_version,
            step_index=self._step_index,
            weights=self.weights,
            pending_active_count=self._pending_active,
            pending_weight_sum=_qfloat(self._pending_weight_sum),
            isolation_events=len(self._isolation_events),
            recent_steps=len(self._history),
        )

    def recent_isolation_events(self) -> tuple[VersionIsolationEvent, ...]:
        return tuple(self._isolation_events)

    def _reset_pending_buffers(self) -> None:
        self._grad_sum = [Decimal("0")] * 4
        self._loss_sum = Decimal("0")
        self._pending_weight_sum = Decimal("0")
        self._pending_active = 0
