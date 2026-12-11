from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from ..acoustic_ver_wal.dto import AcousticRuleVersion
from ..chamber_band_intake.dto import IntakePolicy, WedgeCandidate
from ..chamber_band_intake.facade import ChamberBandIntakeService
from ..cutoff_score_accum.facade import CutoffScoreAccumulator
from ..echo_leak_guard.facade import EchoLeakGuardService, compute_shifted_weights
from ..impedance_mask_norm.facade import ImpedanceMaskNormalizer
from ..wedge_rank_reducer.dto import BandReductionSnapshot
from ..wedge_rank_reducer.facade import WedgeRankReducer
from .dto import BenchmarkReport, FaultReplaySummary, ParityModeSummary, ParityReport

_BANDS = (63.0, 100.0, 125.0, 250.0, 500.0)
_WALLS = ("W-NORTH", "W-SOUTH", "W-EAST", "W-WEST", "W-CEIL")
_FAMILIES = ("melamine-deep", "fiberglass-highq", "basalt-hybrid")


def generate_chamber_dataset(
    num_items: int = 80,
    seed: int = 9925,
    include_extremes: bool = True,
    include_padding: bool = True,
    include_future_leak: bool = True,
    high_baseline_offset: float = 1e8,
) -> list[WedgeCandidate]:
    """Generate deterministic synthetic anechoic chamber acoustic wedge candidates."""
    rng = random.Random(seed)
    base_ts = 1700000000.0
    items: list[WedgeCandidate] = []
    for idx in range(num_items):
        wall = _WALLS[idx % len(_WALLS)]
        band = _BANDS[idx % len(_BANDS)]
        family = _FAMILIES[idx % len(_FAMILIES)]
        outlier = include_extremes and wall == "W-CEIL" and idx % 10 == 4
        alpha = 0.72 if outlier else rng.uniform(0.93, 0.995)
        cutoff = rng.uniform(82.0, 118.0)
        damping = rng.uniform(0.76, 0.95)
        swr = 1.95 if outlier else rng.uniform(1.02, 1.16)
        rel = max(0.05, min(1.0, 0.5 * alpha + 0.3 * damping + 0.1 * (1.0 - abs(cutoff - 100.0) / 100.0)))
        logit = 45000.0 if (include_extremes and idx == 0) else (-45000.0 if (include_extremes and idx == 1) else rng.uniform(-1.2, 1.2))
        ev_ts = base_ts + 500.0 if (include_future_leak and idx == num_items - 1 and num_items >= 12) else base_ts + float(idx % 60)
        items.append(
            WedgeCandidate(
                candidate_id=f"cand-{idx:05d}", chamber_id="CH-ANECHOIC-01", wall_id=wall,
                slot_index=idx % 32, wedge_id=f"WDG-{family[:3].upper()}-{idx % 19:02d}",
                wedge_family=family, band_hz=band, event_ts=ev_ts,
                impedance_rayl=high_baseline_offset + 415.0 + rng.uniform(-14.0, 14.0),
                absorption_alpha=alpha, cutoff_hz_measured=cutoff, cavity_damping=damping,
                standing_wave_ratio=swr, target_relevance=rel, sample_weight=rng.uniform(0.5, 2.0),
                is_maintenance_wall=include_padding and (idx % 17 == 16), is_empty_slot=False,
                is_padding=include_padding and (idx % 13 == 12), raw_logit=logit,
            )
        )
    return items


class WedgeReplayBenchService:
    """Executes five-mode equivalence verification, fault replays, and O(N) memory benchmarks."""

    def __init__(self, tolerance: float = 1e-12) -> None:
        self._tol = tolerance
        self._reducer = WedgeRankReducer()
        self._normalizer = ImpedanceMaskNormalizer()
        self._guard = EchoLeakGuardService()

    def verify_five_mode_parity(
        self,
        candidates: Sequence[WedgeCandidate],
        rule: AcousticRuleVersion,
        seed: int = 9925,
    ) -> ParityReport:
        """Compare single, micro-batch, full-batch, shuffled, multi-shard, and padded runs."""
        clean = [
            c for c in candidates
            if not c.is_padding and not c.is_empty_slot and not c.is_maintenance_wall and c.sample_weight > 0.0
        ]
        padded = list(clean) + [
            WedgeCandidate(
                f"pad-{i}", "CH-ANECHOIC-01", "W-MAINT", 99 + i, f"PAD-{i}", "melamine-deep",
                125.0, 1700000001.0, 1e9 + 999.0, 0.1, 400.0, 0.0, 9.9, 0.0, 5.0,
                is_maintenance_wall=(i % 2 == 1), is_padding=(i % 2 == 0),
            )
            for i in range(6)
        ]
        shuffled = list(clean)
        random.Random(seed + 77).shuffle(shuffled)

        chunks_single = [[c] for c in clean]
        chunks_micro = self._split_micro(clean, (3, 5, 7, 4))
        chunks_shard = [clean[i::4] for i in range(4)]

        runs = [
            self._run_chunks("full_batch", [clean], rule),
            self._run_chunks("single_record", chunks_single, rule),
            self._run_chunks("micro_batch", chunks_micro, rule),
            self._run_chunks("shuffled", [shuffled], rule),
            self._run_chunks("multi_shard", chunks_shard, rule),
            self._run_chunks("padded_full", [padded], rule),
        ]
        modes = tuple(r[0] for r in runs)
        ref_mode, ref_snaps = runs[0]
        max_w_delta = max(abs(w0 - wm) for m in modes[1:] for w0, wm in zip(ref_mode.weights, m.weights))
        max_m_delta = max(self._max_snapshot_delta(ref_snaps, r[1]) for r in runs[1:])
        digests_ok = len({m.digest for m in modes}) == 1
        return ParityReport(
            rule_version=rule.rule_version, modes=modes, max_weight_delta=max_w_delta,
            max_metric_delta=max_m_delta, digests_identical=digests_ok,
            all_passed=digests_ok and max_w_delta <= self._tol and max_m_delta <= self._tol,
        )

    def run_fault_replay(self, num_items: int = 96, seed: int = 9925) -> FaultReplaySummary:
        """Execute full fault-replay suite: 5-mode parity, retraction, version isolation, extreme logits."""
        rule_v1 = AcousticRuleVersion("v1", cutoff_hz=100.0, target_impedance_rayl=415.0, baseline_offset_rayl=1e8)
        rule_v2 = AcousticRuleVersion("v2", cutoff_hz=80.0, target_impedance_rayl=420.0, learning_rate=0.04, baseline_offset_rayl=1e8)
        raw_items = generate_chamber_dataset(num_items=num_items, seed=seed, high_baseline_offset=1e8)
        intake_res = ChamberBandIntakeService(IntakePolicy(max_future_skew_s=0.0)).ingest_batch(
            raw_items, reference_watermark_ts=1700000100.0
        )
        parity = self.verify_five_mode_parity(intake_res.active_candidates, rule_v1, seed=seed)

        base_set, late_set = list(intake_res.active_candidates[:-6]), list(intake_res.active_candidates[-6:])
        base_b, _ = self._reducer.reduce_candidates(base_set, rule_v1)
        comb_b, _ = self._reducer.reduce_candidates(base_set + late_set, rule_v1)
        ret_b = self._reducer.retract_candidates(comb_b, late_set, rule_v1)
        base_rep = self._reducer.finalize_report(base_b, rule_v1)
        ret_rep = self._reducer.finalize_report(ret_b, rule_v1)
        ret_delta = self._max_snapshot_delta(base_rep.snapshots, ret_rep.snapshots)
        ret_ok = ret_delta <= self._tol and base_rep.digest == ret_rep.digest

        dirty_acc = CutoffScoreAccumulator(rule_v1)
        dirty_acc.accumulate_micro_batch(base_set[:8])
        iso_ev = dirty_acc.switch_version(rule_v2, reset_weights=True)
        dirty_acc.accumulate_micro_batch(base_set[8:16])
        dirty_step = dirty_acc.step()

        clean_acc = CutoffScoreAccumulator(rule_v2)
        clean_acc.accumulate_micro_batch(base_set[8:16])
        clean_step = clean_acc.step()
        iso_ok = iso_ev.discarded_pending_samples > 0 and max(abs(a - b) for a, b in zip(dirty_step.weights, clean_step.weights)) <= self._tol

        ext_w = compute_shifted_weights([50000.0, 49999.0, -50000.0, 999999.0], [True, True, True, False], 1.0)
        ext_ok = all(math.isfinite(w) for w in ext_w) and ext_w[3] == 0.0 and abs(sum(ext_w) - 1.0) <= 1e-12
        overall = parity.all_passed and ret_ok and iso_ok and ext_ok and len(intake_res.future_leaked_ids) >= 1
        return FaultReplaySummary(
            parity=parity, retraction_max_delta=ret_delta, retraction_passed=ret_ok,
            version_isolation_ok=iso_ok, extreme_score_stable=ext_ok,
            future_leak_blocked_count=len(intake_res.future_leaked_ids), overall_passed=overall,
        )

    def run_memory_throughput_bench(self, items: int = 600, batches: int = 12, seed: int = 9925) -> BenchmarkReport:
        """Measure streaming throughput, P95 batch latency, and tracemalloc peak memory."""
        batches = max(1, min(batches, items))
        batch_size = max(1, items // batches)
        rule = AcousticRuleVersion(rule_version="v1", baseline_offset_rayl=1e8)
        intake = ChamberBandIntakeService()
        acc = CutoffScoreAccumulator(rule)
        latencies: list[float] = []
        active_total = 0

        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            for b_idx in range(batches):
                b_items = generate_chamber_dataset(
                    num_items=batch_size, seed=seed + b_idx,
                    include_extremes=(b_idx == 0), include_future_leak=False, high_baseline_offset=1e8,
                )
                b_t0 = time.perf_counter()
                res = intake.ingest_batch(b_items, reference_watermark_ts=1700000500.0 + b_idx)
                self._normalizer.normalize_intake(res, rule)
                buckets, masked_cnt = self._reducer.reduce_candidates(res.active_candidates, rule)
                rep = self._reducer.finalize_report(buckets, rule, masked_cnt)
                acc.accumulate_micro_batch(res.active_candidates)
                step_res = acc.step()
                self._guard.evaluate_and_rank(res.active_candidates, rule, step_result=step_res, snapshots=rep.snapshots)
                latencies.append((time.perf_counter() - b_t0) * 1000.0)
                active_total += len(res.active_candidates)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        elapsed_ms = max((time.perf_counter() - t_start) * 1000.0, 1e-3)
        total_processed = batch_size * batches
        sorted_lat = sorted(latencies)
        p95_idx = max(0, min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1))
        peak_kb = peak_bytes / 1024.0
        return BenchmarkReport(
            total_items=total_processed, total_batches=batches, active_processed=active_total,
            elapsed_ms=elapsed_ms, items_per_sec=total_processed / (elapsed_ms / 1000.0),
            p95_batch_ms=sorted_lat[p95_idx], peak_memory_kb=peak_kb,
            bytes_per_item=peak_bytes / max(total_processed, 1), linear_memory_ok=peak_kb < 32768.0,
        )

    def _run_chunks(
        self,
        mode_name: str,
        chunks: Sequence[Sequence[WedgeCandidate]],
        rule: AcousticRuleVersion,
    ) -> tuple[ParityModeSummary, tuple[BandReductionSnapshot, ...]]:
        shard_maps = []
        acc = CutoffScoreAccumulator(rule)
        for chunk in chunks:
            s_map, _ = self._reducer.reduce_candidates(chunk, rule)
            shard_maps.append(s_map)
            acc.accumulate_micro_batch(chunk)
        merged = self._reducer.merge_shard_maps(shard_maps)
        report = self._reducer.finalize_report(merged, rule)
        step = acc.step()
        return ParityModeSummary(mode_name, report.digest, step.weights, step.mean_loss, report.total_active), report.snapshots

    @staticmethod
    def _split_micro(items: Sequence[WedgeCandidate], sizes: Sequence[int]) -> list[Sequence[WedgeCandidate]]:
        out: list[Sequence[WedgeCandidate]] = []
        cursor, idx = 0, 0
        while cursor < len(items):
            sz = sizes[idx % len(sizes)]
            out.append(items[cursor : cursor + sz])
            cursor += sz
            idx += 1
        return out

    @staticmethod
    def _max_snapshot_delta(ref: Sequence[BandReductionSnapshot], other: Sequence[BandReductionSnapshot]) -> float:
        if len(ref) != len(other):
            return float("inf")
        max_d = 0.0
        for a, b in zip(ref, other):
            max_d = max(
                max_d, abs(a.mean_impedance - b.mean_impedance), abs(a.variance_impedance - b.variance_impedance),
                abs(a.mean_absorption - b.mean_absorption), abs(a.mean_cutoff_margin - b.mean_cutoff_margin),
                abs(a.composite_rank_score - b.composite_rank_score),
            )
        return max_d
