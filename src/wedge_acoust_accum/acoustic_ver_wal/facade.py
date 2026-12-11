from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Iterable

from .dto import (
    AcousticRuleVersion,
    BandCommitRecord,
    BatchContentMismatchError,
    CommittedBatchPayload,
    CommitReceipt,
    OptimisticLockError,
    RollbackReceipt,
    WedgeCheckpointRecord,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS acoustic_rules (
    rule_version TEXT PRIMARY KEY, cutoff_hz REAL NOT NULL, target_impedance_rayl REAL NOT NULL,
    learning_rate REAL NOT NULL, grad_clip_norm REAL NOT NULL, decay_factor REAL NOT NULL,
    leak_z_threshold REAL NOT NULL, baseline_offset_rayl REAL NOT NULL, scale_floor REAL NOT NULL,
    weight_temperature REAL NOT NULL, is_active INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, note TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS band_commits (
    batch_key TEXT PRIMARY KEY, rule_version TEXT NOT NULL, status TEXT NOT NULL,
    active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, retracted_count INTEGER NOT NULL DEFAULT 0,
    watermark_ts REAL NOT NULL, accumulator_digest TEXT NOT NULL, payload_json TEXT NOT NULL, committed_at REAL NOT NULL,
    state_epoch INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (rule_version) REFERENCES acoustic_rules(rule_version)
);
CREATE TABLE IF NOT EXISTS wedge_checkpoints (
    checkpoint_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, step_index INTEGER NOT NULL,
    weights_json TEXT NOT NULL, accumulator_digest TEXT NOT NULL, quarantined_walls_json TEXT NOT NULL, created_at REAL NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES acoustic_rules(rule_version)
);
CREATE TABLE IF NOT EXISTS store_meta (
    meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL
);
"""

_EPOCH_KEY = "state_epoch"


class AcousticVersionWalStore:
    """SQLite WAL state store for acoustic rules, idempotent band commits, and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for pragma in (
                "PRAGMA journal_mode=WAL",
                "PRAGMA synchronous=NORMAL",
                "PRAGMA foreign_keys=ON",
                "PRAGMA busy_timeout=5000",
            ):
                self._conn.execute(pragma)
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_schema()
            row = self._conn.execute(
                "SELECT rule_version FROM acoustic_rules WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if row is None:
                self.register_rule_version(AcousticRuleVersion(rule_version="v1", note="initial-default"), activate=True)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _migrate_schema(self) -> None:
        """Bring pre-existing database files up to the current schema in place."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(band_commits)")}
        if "state_epoch" not in cols:
            self._conn.execute("ALTER TABLE band_commits ADD COLUMN state_epoch INTEGER NOT NULL DEFAULT 0")

    def _current_epoch(self) -> int:
        row = self._conn.execute(
            "SELECT meta_value FROM store_meta WHERE meta_key = ?", (_EPOCH_KEY,)
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def _bump_state_epoch(self) -> int:
        """Advance the commit-log fence; must be called inside a write transaction.

        Commits are stamped with the epoch at insert time. Bumping the epoch on
        every version activation or rollback guarantees that a later rebuild
        only replays batches committed under the currently active generation,
        so stale-generation state can never resurrect after a restart.
        """
        next_epoch = self._current_epoch() + 1
        self._conn.execute(
            "INSERT OR REPLACE INTO store_meta (meta_key, meta_value) VALUES (?, ?)",
            (_EPOCH_KEY, str(next_epoch)),
        )
        return next_epoch

    def get_active_rule(self) -> AcousticRuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM acoustic_rules WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("No active acoustic rule version found in store")
            return self._row_to_rule(row)

    def list_rules(self) -> list[AcousticRuleVersion]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM acoustic_rules ORDER BY created_at ASC, rule_version ASC").fetchall()
            return [self._row_to_rule(r) for r in rows]

    def register_rule_version(
        self,
        rule: AcousticRuleVersion,
        activate: bool = False,
        expected_active_version: str | None = None,
    ) -> AcousticRuleVersion:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute("SELECT rule_version FROM acoustic_rules WHERE is_active = 1 LIMIT 1").fetchone()
                actual = cur["rule_version"] if cur else None
                if expected_active_version is not None and actual != expected_active_version:
                    raise OptimisticLockError(f"Expected active rule {expected_active_version}, found {actual}")
                if activate:
                    self._conn.execute("UPDATE acoustic_rules SET is_active = 0 WHERE is_active = 1")
                    self._bump_state_epoch()
                self._conn.execute(
                    "INSERT OR REPLACE INTO acoustic_rules VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        rule.rule_version, rule.cutoff_hz, rule.target_impedance_rayl, rule.learning_rate,
                        rule.grad_clip_norm, rule.decay_factor, rule.leak_z_threshold, rule.baseline_offset_rayl,
                        rule.scale_floor, rule.weight_temperature, 1 if activate else 0, now, rule.note,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return rule

    def record_band_commit(
        self,
        batch_key: str,
        rule_version: str,
        active_count: int,
        masked_count: int,
        watermark_ts: float,
        accumulator_digest: str,
        payload_meta: dict[str, object] | None = None,
        content_fingerprint: str | None = None,
    ) -> CommitReceipt:
        """Persist a batch commit idempotently under BEGIN IMMEDIATE.

        A resubmission with the same ``batch_key`` but a different
        ``content_fingerprint`` is rejected with :class:`BatchContentMismatchError`;
        an identical resubmission returns the original receipt untouched.
        """
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                ex = self._conn.execute(
                    "SELECT batch_key, rule_version, status, accumulator_digest, payload_json FROM band_commits WHERE batch_key = ?",
                    (batch_key,),
                ).fetchone()
                if ex is not None:
                    stored_fp = self._extract_fingerprint(ex["payload_json"])
                    if (
                        content_fingerprint is not None
                        and stored_fp is not None
                        and stored_fp != content_fingerprint
                    ):
                        raise BatchContentMismatchError(
                            f"batch_key {batch_key!r} already committed with different content "
                            f"(stored fingerprint {stored_fp}, incoming {content_fingerprint})"
                        )
                    self._conn.execute("COMMIT")
                    return CommitReceipt(ex["batch_key"], ex["rule_version"], True, ex["status"], ex["accumulator_digest"])
                epoch = self._current_epoch()
                self._conn.execute(
                    "INSERT INTO band_commits VALUES (?, ?, 'COMMITTED', ?, ?, 0, ?, ?, ?, ?, ?)",
                    (
                        batch_key, rule_version, int(active_count), int(masked_count),
                        float(watermark_ts), accumulator_digest, json.dumps(payload_meta or {}, sort_keys=True), now, epoch,
                    ),
                )
                self._conn.execute("COMMIT")
                return CommitReceipt(batch_key, rule_version, False, "COMMITTED", accumulator_digest)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _extract_fingerprint(payload_json: str) -> str | None:
        try:
            payload = json.loads(payload_json)
        except (TypeError, json.JSONDecodeError):
            return None
        fp = payload.get("content_fingerprint") if isinstance(payload, dict) else None
        return str(fp) if fp else None

    def get_commit(self, batch_key: str) -> BandCommitRecord | None:
        """Look up one commit row by batch_key, or None when unknown."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM band_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            return self._row_to_commit(row) if row is not None else None

    def get_commit_payload(self, batch_key: str) -> dict[str, object] | None:
        """Return the persisted payload (candidates, fingerprint, outcome) of one batch."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM band_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(row["payload_json"])
            return payload if isinstance(payload, dict) else None

    def save_commit_outcome(self, batch_key: str, outcome: dict[str, object]) -> None:
        """Persist the first-published alignment receipt for idempotent replay."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT payload_json FROM band_commits WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown batch_key for outcome save: {batch_key}")
                payload = json.loads(row["payload_json"])
                if not isinstance(payload, dict):
                    payload = {}
                payload["outcome"] = outcome
                self._conn.execute(
                    "UPDATE band_commits SET payload_json = ? WHERE batch_key = ?",
                    (json.dumps(payload, sort_keys=True), batch_key),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def update_commit_digest(self, batch_key: str, accumulator_digest: str) -> None:
        """Refresh the canonical post-batch reduction digest of one commit row."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "UPDATE band_commits SET accumulator_digest = ? WHERE batch_key = ?",
                    (accumulator_digest, batch_key),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_committed_batches(self) -> list[CommittedBatchPayload]:
        """List non-retracted commits of the active epoch and rule, in canonical order.

        Canonical order is ``batch_key`` ascending: it is derived purely from
        client-supplied identity, never from arrival order, so a replay always
        reconstructs the same derived state regardless of submission sequence.
        """
        with self._lock:
            epoch = self._current_epoch()
            active = self.get_active_rule().rule_version
            rows = self._conn.execute(
                "SELECT *, LENGTH(payload_json) AS payload_len FROM band_commits "
                "WHERE status = 'COMMITTED' AND state_epoch = ? AND rule_version = ? "
                "ORDER BY batch_key ASC",
                (epoch, active),
            ).fetchall()
            out: list[CommittedBatchPayload] = []
            for r in rows:
                payload = json.loads(r["payload_json"])
                out.append(
                    CommittedBatchPayload(
                        record=self._row_to_commit(r),
                        payload=payload if isinstance(payload, dict) else {},
                        payload_bytes=int(r["payload_len"]),
                    )
                )
            return out

    def committed_stats(self) -> tuple[int, int, int]:
        """Return (batch_count, total_active_items, total_payload_bytes) for the active epoch."""
        with self._lock:
            epoch = self._current_epoch()
            active = self.get_active_rule().rule_version
            row = self._conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(active_count), 0) AS items, "
                "COALESCE(SUM(LENGTH(payload_json)), 0) AS bytes "
                "FROM band_commits WHERE status = 'COMMITTED' AND state_epoch = ? AND rule_version = ?",
                (epoch, active),
            ).fetchone()
            return int(row["n"]), int(row["items"]), int(row["bytes"])

    def retract_band_commit(self, batch_key: str, retracted_count: int, new_digest: str | None = None) -> BandCommitRecord:
        """Atomically mark a previously committed band batch as RETRACTED."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self._conn.execute("SELECT 1 FROM band_commits WHERE batch_key = ?", (batch_key,)).fetchone() is None:
                    raise KeyError(f"Unknown batch_key for retraction: {batch_key}")
                if new_digest is None:
                    self._conn.execute(
                        "UPDATE band_commits SET status = 'RETRACTED', retracted_count = ? WHERE batch_key = ?",
                        (int(retracted_count), batch_key),
                    )
                else:
                    self._conn.execute(
                        "UPDATE band_commits SET status = 'RETRACTED', retracted_count = ?, accumulator_digest = ? WHERE batch_key = ?",
                        (int(retracted_count), new_digest, batch_key),
                    )
                updated = self._conn.execute("SELECT * FROM band_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_commit(updated)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def save_checkpoint(
        self,
        checkpoint_id: str,
        rule_version: str,
        step_index: int,
        weights: Iterable[float],
        accumulator_digest: str,
        quarantined_walls: Iterable[str],
    ) -> WedgeCheckpointRecord:
        now = time.time()
        w_tup = tuple(float(w) for w in weights)
        q_tup = tuple(sorted(str(w) for w in quarantined_walls))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT OR REPLACE INTO wedge_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (checkpoint_id, rule_version, int(step_index), json.dumps(list(w_tup)), accumulator_digest, json.dumps(list(q_tup)), now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return WedgeCheckpointRecord(checkpoint_id, rule_version, int(step_index), w_tup, accumulator_digest, q_tup, now)

    def rollback_rule_version(
        self,
        target_version: str,
        expected_current_version: str,
        reason: str = "operator-rollback",
    ) -> RollbackReceipt:
        """Atomically roll back active rule with optimistic lock and clean checkpoint fence."""
        now = time.time()
        ckpt_id = f"rb-{target_version}-{int(now * 1000000)}"
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self._conn.execute("SELECT rule_version FROM acoustic_rules WHERE is_active = 1 LIMIT 1").fetchone()
                cur_ver = active["rule_version"] if active else ""
                if cur_ver != expected_current_version:
                    raise OptimisticLockError(f"Optimistic lock failed: expected {expected_current_version}, active is {cur_ver}")
                if self._conn.execute("SELECT 1 FROM acoustic_rules WHERE rule_version = ?", (target_version,)).fetchone() is None:
                    raise KeyError(f"Target rule_version not registered: {target_version}")
                self._conn.execute("UPDATE acoustic_rules SET is_active = 0 WHERE is_active = 1")
                self._conn.execute("UPDATE acoustic_rules SET is_active = 1 WHERE rule_version = ?", (target_version,))
                self._bump_state_epoch()
                self._conn.execute(
                    "INSERT INTO wedge_checkpoints VALUES (?, ?, 0, ?, ?, '[]', ?)",
                    (ckpt_id, target_version, json.dumps([0.0, 0.0, 0.0, 0.0]), f"rollback:{cur_ver}->{target_version}", now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return RollbackReceipt(expected_current_version, target_version, ckpt_id, reason, True)

    def list_commits(self, limit: int = 50) -> list[BandCommitRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM band_commits ORDER BY committed_at DESC, batch_key ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def latest_checkpoint(self, rule_version: str | None = None) -> WedgeCheckpointRecord | None:
        with self._lock:
            sql = "SELECT * FROM wedge_checkpoints ORDER BY created_at DESC LIMIT 1" if rule_version is None else "SELECT * FROM wedge_checkpoints WHERE rule_version = ? ORDER BY created_at DESC LIMIT 1"
            row = self._conn.execute(sql, () if rule_version is None else (rule_version,)).fetchone()
            if row is None:
                return None
            return WedgeCheckpointRecord(
                row["checkpoint_id"], row["rule_version"], int(row["step_index"]),
                tuple(float(v) for v in json.loads(row["weights_json"])), row["accumulator_digest"],
                tuple(str(v) for v in json.loads(row["quarantined_walls_json"])), float(row["created_at"]),
            )

    @staticmethod
    def _row_to_rule(r: sqlite3.Row) -> AcousticRuleVersion:
        return AcousticRuleVersion(
            r["rule_version"], float(r["cutoff_hz"]), float(r["target_impedance_rayl"]),
            float(r["learning_rate"]), float(r["grad_clip_norm"]), float(r["decay_factor"]),
            float(r["leak_z_threshold"]), float(r["baseline_offset_rayl"]),
            float(r["scale_floor"]), float(r["weight_temperature"]), r["note"],
        )

    @staticmethod
    def _row_to_commit(r: sqlite3.Row) -> BandCommitRecord:
        return BandCommitRecord(
            r["batch_key"], r["rule_version"], r["status"], int(r["active_count"]),
            int(r["masked_count"]), int(r["retracted_count"]), float(r["watermark_ts"]),
            r["accumulator_digest"], float(r["committed_at"]),
        )
