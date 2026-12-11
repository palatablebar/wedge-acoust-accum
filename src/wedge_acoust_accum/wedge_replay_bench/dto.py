from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParityModeSummary:
    """Digest and numeric outputs captured for one execution mode."""

    mode: str
    digest: str
    weights: tuple[float, float, float, float]
    mean_loss: float
    active_count: int


@dataclass(frozen=True, slots=True)
class ParityReport:
    """Five-mode plus padded numerical equivalence verification report."""

    rule_version: str
    modes: tuple[ParityModeSummary, ...]
    max_weight_delta: float
    max_metric_delta: float
    digests_identical: bool
    all_passed: bool


@dataclass(frozen=True, slots=True)
class FaultReplaySummary:
    """Combined parity, late-retraction, extreme-logit, and version-isolation fault replay report."""

    parity: ParityReport
    retraction_max_delta: float
    retraction_passed: bool
    version_isolation_ok: bool
    extreme_score_stable: bool
    future_leak_blocked_count: int
    overall_passed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.parity.rule_version,
            "digests_identical": self.parity.digests_identical,
            "max_weight_delta": self.parity.max_weight_delta,
            "max_metric_delta": self.parity.max_metric_delta,
            "retraction_max_delta": self.retraction_max_delta,
            "retraction_passed": self.retraction_passed,
            "version_isolation_ok": self.version_isolation_ok,
            "extreme_score_stable": self.extreme_score_stable,
            "future_leak_blocked_count": self.future_leak_blocked_count,
            "overall_passed": self.overall_passed,
            "modes": [
                {
                    "mode": m.mode,
                    "digest": m.digest,
                    "active_count": m.active_count,
                    "mean_loss": m.mean_loss,
                    "weights": list(m.weights),
                }
                for m in self.parity.modes
            ],
        }


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Throughput, P95 latency, and tracemalloc O(N) peak memory benchmark result."""

    total_items: int
    total_batches: int
    active_processed: int
    elapsed_ms: float
    items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    bytes_per_item: float
    linear_memory_ok: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "total_items": self.total_items,
            "total_batches": self.total_batches,
            "active_processed": self.active_processed,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "linear_memory_ok": self.linear_memory_ok,
        }
