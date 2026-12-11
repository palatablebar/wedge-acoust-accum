from __future__ import annotations

from dataclasses import dataclass


class OptimisticLockError(RuntimeError):
    """Raised when a versioned rule mutation fails its expected active version guard."""


class BatchContentMismatchError(ValueError):
    """Raised when a batch_key is resubmitted with different effective content."""


@dataclass(frozen=True, slots=True)
class AcousticRuleVersion:
    """Versioned acoustic impedance and ranking rule propagated across pipeline modules."""

    rule_version: str
    cutoff_hz: float = 100.0
    target_impedance_rayl: float = 415.0
    learning_rate: float = 0.05
    grad_clip_norm: float = 1.5
    decay_factor: float = 0.96
    leak_z_threshold: float = 3.0
    baseline_offset_rayl: float = 0.0
    scale_floor: float = 1e-9
    weight_temperature: float = 1.0
    note: str = "baseline"

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version, "cutoff_hz": self.cutoff_hz,
            "target_impedance_rayl": self.target_impedance_rayl, "learning_rate": self.learning_rate,
            "grad_clip_norm": self.grad_clip_norm, "decay_factor": self.decay_factor,
            "leak_z_threshold": self.leak_z_threshold, "baseline_offset_rayl": self.baseline_offset_rayl,
            "scale_floor": self.scale_floor, "weight_temperature": self.weight_temperature, "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class BandCommitRecord:
    """Persistent idempotent commit entry for an aligned acoustic band batch."""

    batch_key: str
    rule_version: str
    status: str
    active_count: int
    masked_count: int
    retracted_count: int
    watermark_ts: float
    accumulator_digest: str
    committed_at: float


@dataclass(frozen=True, slots=True)
class CommitReceipt:
    """Outcome of recording a batch commit under idempotency protection."""

    batch_key: str
    rule_version: str
    already_committed: bool
    status: str
    accumulator_digest: str


@dataclass(frozen=True, slots=True)
class WedgeCheckpointRecord:
    """Versioned optimizer and reducer checkpoint persisted in SQLite WAL."""

    checkpoint_id: str
    rule_version: str
    step_index: int
    weights: tuple[float, ...]
    accumulator_digest: str
    quarantined_walls: tuple[str, ...]
    created_at: float


@dataclass(frozen=True, slots=True)
class CommittedBatchPayload:
    """One committed (non-retracted) batch row joined with its persisted payload."""

    record: "BandCommitRecord"
    payload: dict[str, object]
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RollbackReceipt:
    """Audit receipt returned after atomic version switch or rollback."""

    previous_version: str
    active_version: str
    checkpoint_id: str
    reason: str
    isolated_stale_state: bool
