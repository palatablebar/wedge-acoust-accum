from __future__ import annotations

import random
import unittest

from wedge_acoust_accum.acoustic_ver_wal import AcousticRuleVersion
from wedge_acoust_accum.chamber_band_intake import WedgeCandidate
from wedge_acoust_accum.cutoff_score_accum import CutoffScoreAccumulator


def _make_batch(n: int = 16) -> list[WedgeCandidate]:
    rng = random.Random(101)
    return [
        WedgeCandidate(
            f"g-{i}", "CH-01", "W-N", i, f"WDG-{i}", "melamine-deep", 125.0, 10.0 + i,
            415.0 + rng.uniform(-12.0, 12.0), rng.uniform(0.90, 0.99), rng.uniform(85.0, 115.0),
            rng.uniform(0.75, 0.95), rng.uniform(1.01, 1.15), rng.uniform(0.3, 0.95), rng.uniform(0.5, 2.0),
        )
        for i in range(n)
    ]


class TestCutoffScoreAccum(unittest.TestCase):
    def test_micro_batch_accumulation_equals_full_batch_gradient(self) -> None:
        rule = AcousticRuleVersion(rule_version="v1", learning_rate=0.05, grad_clip_norm=5.0)
        batch = _make_batch(16)

        full_acc = CutoffScoreAccumulator(rule)
        full_acc.accumulate_micro_batch(batch)
        full_step = full_acc.step()

        mb_acc = CutoffScoreAccumulator(rule)
        for idx in range(0, len(batch), 3):
            mb_acc.accumulate_micro_batch(batch[idx : idx + 3])
        mb_step = mb_acc.step()

        for a, b in zip(full_step.weights, mb_step.weights):
            self.assertLessEqual(abs(a - b), 1e-12)
        self.assertLessEqual(abs(full_step.mean_loss - mb_step.mean_loss), 1e-12)

    def test_single_record_and_shuffled_order_gradient_parity(self) -> None:
        rule = AcousticRuleVersion(rule_version="v1", learning_rate=0.05)
        batch = _make_batch(14)

        ref_acc = CutoffScoreAccumulator(rule)
        ref_acc.accumulate_micro_batch(batch)
        ref_step = ref_acc.step()

        shuffled = list(batch)
        random.Random(77).shuffle(shuffled)
        one_acc = CutoffScoreAccumulator(rule)
        for item in shuffled:
            one_acc.accumulate_micro_batch([item])
        one_step = one_acc.step()

        for a, b in zip(ref_step.weights, one_step.weights):
            self.assertLessEqual(abs(a - b), 1e-12)

    def test_padding_and_masked_samples_excluded_from_denominator(self) -> None:
        rule = AcousticRuleVersion(rule_version="v1")
        clean = _make_batch(8)
        padded = list(clean) + [
            WedgeCandidate(
                f"pad-{i}", "CH-01", "W-M", 90 + i, f"P-{i}", "melamine-deep", 125.0, 10.0,
                1000.0, 0.1, 300.0, 0.0, 5.0, 10.0, 50.0, is_maintenance_wall=(i % 2 == 1), is_padding=(i % 2 == 0),
            )
            for i in range(4)
        ]
        a1 = CutoffScoreAccumulator(rule)
        a1.accumulate_micro_batch(clean)
        s1 = a1.step()

        a2 = CutoffScoreAccumulator(rule)
        receipt = a2.accumulate_micro_batch(padded)
        s2 = a2.step()

        self.assertEqual(receipt.micro_batch_masked, 4)
        self.assertEqual(s1.active_samples, s2.active_samples)
        for w1, w2 in zip(s1.weights, s2.weights):
            self.assertLessEqual(abs(w1 - w2), 1e-12)

    def test_l2_gradient_norm_clipping_enforced(self) -> None:
        rule = AcousticRuleVersion(rule_version="v1", grad_clip_norm=0.05)
        batch = [WedgeCandidate("huge", "CH-01", "W-N", 0, "WDG-H", "melamine-deep", 125.0, 1.0, 415.0, 0.98, 80.0, 0.9, 1.0, 50.0, 1.0)]
        acc = CutoffScoreAccumulator(rule)
        acc.accumulate_micro_batch(batch)
        res = acc.step()
        self.assertTrue(res.was_clipped)
        self.assertAlmostEqual(res.clipped_grad_norm, 0.05, places=9)

    def test_exponential_learning_rate_decay_schedule(self) -> None:
        rule = AcousticRuleVersion(rule_version="v1", learning_rate=0.1, decay_factor=0.5)
        batch = _make_batch(4)
        acc = CutoffScoreAccumulator(rule)
        acc.accumulate_micro_batch(batch)
        s1 = acc.step()
        acc.accumulate_micro_batch(batch)
        s2 = acc.step()
        self.assertAlmostEqual(s1.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(s2.effective_lr, 0.05, places=12)

    def test_version_switch_isolates_and_flushes_stale_pending_gradients(self) -> None:
        r1 = AcousticRuleVersion(rule_version="v1", cutoff_hz=100.0)
        r2 = AcousticRuleVersion(rule_version="v2", cutoff_hz=80.0)
        batch = _make_batch(10)

        dirty = CutoffScoreAccumulator(r1)
        dirty.accumulate_micro_batch(batch[:5])
        ev = dirty.switch_version(r2, reset_weights=True)
        self.assertEqual(ev.discarded_pending_samples, 5)
        dirty.accumulate_micro_batch(batch[5:])
        dirty_step = dirty.step()

        clean = CutoffScoreAccumulator(r2)
        clean.accumulate_micro_batch(batch[5:])
        clean_step = clean.step()

        for w1, w2 in zip(dirty_step.weights, clean_step.weights):
            self.assertLessEqual(abs(w1 - w2), 1e-12)

    def test_empty_step_is_safe_noop(self) -> None:
        rule = AcousticRuleVersion(rule_version="v1")
        acc = CutoffScoreAccumulator(rule)
        before = acc.weights
        step = acc.step()
        self.assertEqual(step.active_samples, 0)
        self.assertEqual(step.weights, before)


if __name__ == "__main__":
    unittest.main()
