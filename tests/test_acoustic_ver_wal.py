from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from wedge_acoust_accum.acoustic_ver_wal import (
    AcousticRuleVersion,
    AcousticVersionWalStore,
    OptimisticLockError,
)


class TestAcousticVerWal(unittest.TestCase):
    def test_wal_mode_enabled_on_file_backed_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "acoustic.db"
            store = AcousticVersionWalStore(db_path=db_path)
            try:
                rule = store.get_active_rule()
                self.assertEqual(rule.rule_version, "v1")
                conn = sqlite3.connect(str(db_path))
                try:
                    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                    self.assertEqual(str(mode).lower(), "wal")
                finally:
                    conn.close()
            finally:
                store.close()

    def test_idempotent_band_commit_prevents_double_counting(self) -> None:
        store = AcousticVersionWalStore(":memory:")
        try:
            r1 = store.record_band_commit(
                batch_key="batch-001",
                rule_version="v1",
                active_count=12,
                masked_count=2,
                watermark_ts=100.0,
                accumulator_digest="dig-abc",
            )
            r2 = store.record_band_commit(
                batch_key="batch-001",
                rule_version="v1",
                active_count=99,
                masked_count=0,
                watermark_ts=200.0,
                accumulator_digest="dig-different",
            )
            self.assertFalse(r1.already_committed)
            self.assertTrue(r2.already_committed)
            self.assertEqual(r2.accumulator_digest, "dig-abc")
            self.assertEqual(len(store.list_commits()), 1)
        finally:
            store.close()

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        store = AcousticVersionWalStore(":memory:")
        try:
            v2 = AcousticRuleVersion(rule_version="v2", cutoff_hz=80.0)
            store.register_rule_version(v2, activate=True, expected_active_version="v1")
            v3 = AcousticRuleVersion(rule_version="v3", cutoff_hz=70.0)
            with self.assertRaises(OptimisticLockError):
                store.register_rule_version(v3, activate=True, expected_active_version="v1")
        finally:
            store.close()

    def test_rollback_rule_version_switches_atomically_and_creates_checkpoint(self) -> None:
        store = AcousticVersionWalStore(":memory:")
        try:
            store.register_rule_version(
                AcousticRuleVersion(rule_version="v2", cutoff_hz=80.0),
                activate=True,
                expected_active_version="v1",
            )
            receipt = store.rollback_rule_version(
                target_version="v1",
                expected_current_version="v2",
                reason="drift-detected",
            )
            self.assertEqual(receipt.previous_version, "v2")
            self.assertEqual(receipt.active_version, "v1")
            self.assertTrue(receipt.isolated_stale_state)
            self.assertEqual(store.get_active_rule().rule_version, "v1")
            ckpt = store.latest_checkpoint("v1")
            self.assertIsNotNone(ckpt)
            assert ckpt is not None
            self.assertEqual(ckpt.checkpoint_id, receipt.checkpoint_id)
        finally:
            store.close()

    def test_retract_band_commit_updates_status_and_digest(self) -> None:
        store = AcousticVersionWalStore(":memory:")
        try:
            store.record_band_commit("b-late", "v1", 10, 1, 50.0, "dig-1")
            updated = store.retract_band_commit("b-late", retracted_count=3, new_digest="dig-2")
            self.assertEqual(updated.status, "RETRACTED")
            self.assertEqual(updated.retracted_count, 3)
            self.assertEqual(updated.accumulator_digest, "dig-2")
        finally:
            store.close()

    def test_checkpoint_save_and_latest_lookup_by_version(self) -> None:
        store = AcousticVersionWalStore(":memory:")
        try:
            store.save_checkpoint(
                checkpoint_id="ck-1",
                rule_version="v1",
                step_index=3,
                weights=(0.3, 0.4, 0.2, 0.1),
                accumulator_digest="dig-ck",
                quarantined_walls=("W-CEIL",),
            )
            ckpt = store.latest_checkpoint("v1")
            self.assertIsNotNone(ckpt)
            assert ckpt is not None
            self.assertEqual(ckpt.step_index, 3)
            self.assertEqual(ckpt.quarantined_walls, ("W-CEIL",))
        finally:
            store.close()

    def test_rollback_unknown_version_raises_key_error(self) -> None:
        store = AcousticVersionWalStore(":memory:")
        try:
            with self.assertRaises(KeyError):
                store.rollback_rule_version("v999", expected_current_version="v1")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
