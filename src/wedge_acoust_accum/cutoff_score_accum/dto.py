from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MicroBatchReceipt:
    """Summary of one micro-batch gradient accumulation call."""

    rule_version: str
    micro_batch_active: int
    micro_batch_masked: int
    pending_active_total: int
    pending_weight_sum: float
    micro_batch_loss_sum: float


@dataclass(frozen=True, slots=True)
class GradientStepResult:
    """Result of applying an accumulated optimizer step with clipping and decay."""

    rule_version: str
    step_index: int
    effective_lr: float
    active_samples: int
    mean_loss: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    applied_gradient: tuple[float, float, float, float]
    weights: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class VersionIsolationEvent:
    """Audit record when a version switch or rollback flushes stale gradient buffers."""

    previous_version: str
    new_version: str
    discarded_pending_samples: int
    weights_reset: bool


@dataclass(frozen=True, slots=True)
class AccumulatorStateSnapshot:
    """Read-only diagnostic snapshot of current optimizer and pending micro-batch buffer."""

    rule_version: str
    step_index: int
    weights: tuple[float, float, float, float]
    pending_active_count: int
    pending_weight_sum: float
    isolation_events: int
    recent_steps: int
