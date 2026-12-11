"""Persistent reservations for ACU operations and their model steps."""
from __future__ import annotations

import os
import sqlite3
import stat
from contextlib import closing, contextmanager
from hashlib import sha256
from hmac import compare_digest, digest
from time import time
from uuid import UUID, uuid4


_PILOT_CHECKPOINT_SECONDS = 300


def matches_secret(content: bytes, bearer: str, service_key: str) -> bool:
    return any(secret.encode("ascii") in content for secret in (bearer.removeprefix("sk-"), service_key))


class ACULedger:
    def __init__(self, path: str):
        self.path = path
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError("The ACU operation ledger must be an owner-only regular file")
        finally:
            os.close(descriptor)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS operations (
                    tenant TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    caller_mac BLOB NOT NULL,
                    request_hash BLOB NOT NULL,
                    result BLOB,
                    PRIMARY KEY (tenant, operation_id)
                );
                CREATE TABLE IF NOT EXISTS model_steps (
                    tenant TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    call_key TEXT NOT NULL UNIQUE,
                    endpoint TEXT NOT NULL,
                    request_hash BLOB NOT NULL,
                    PRIMARY KEY (tenant, operation_id, step),
                    FOREIGN KEY (tenant, operation_id) REFERENCES operations (tenant, operation_id)
                );
                CREATE TABLE IF NOT EXISTS pilot_retries (
                    tenant TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    PRIMARY KEY (tenant, operation_id),
                    FOREIGN KEY (tenant, operation_id) REFERENCES operations (tenant, operation_id)
                );
                CREATE TABLE IF NOT EXISTS pilot_steps (
                    tenant TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    logical_step INTEGER NOT NULL,
                    physical_step INTEGER NOT NULL,
                    result BLOB,
                    retryable INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (tenant, operation_id, logical_step),
                    FOREIGN KEY (tenant, operation_id, physical_step) REFERENCES model_steps (tenant, operation_id, step)
                );
                CREATE TABLE IF NOT EXISTS pilot_windows (
                    tenant TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    expires_at INTEGER NOT NULL,
                    PRIMARY KEY (tenant, operation_id),
                    FOREIGN KEY (tenant, operation_id) REFERENCES operations (tenant, operation_id)
                );
            """)
            self.prune_pilot_checkpoints(db, int(time()))

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5, uri=False)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA secure_delete = ON")
            yield db

    @staticmethod
    def caller_mac(service_key: str, tenant: str, bearer: str) -> bytes:
        return digest(service_key.encode("ascii"), f"plugmem-caller-v1\n{tenant}\n{bearer}".encode("ascii"), "sha256")

    @staticmethod
    def idle_mac(service_key: str, tenant: str, grant: str) -> bytes:
        return digest(service_key.encode("ascii"), f"plugmem-idle-v1\n{tenant}\n{grant}".encode("ascii"), "sha256")

    def begin(
        self, scope: tuple[str, str], caller_mac: bytes, request_hash: bytes, pilot_learning: bool = False,
    ) -> tuple[str, bytes | None, int]:
        with self.connect() as db:
            inserted = db.execute(
                "INSERT INTO operations (tenant,operation_id,caller_mac,request_hash) VALUES (?,?,?,?) "
                "ON CONFLICT (tenant,operation_id) DO NOTHING", (*scope, caller_mac, request_hash),
            )
            now = int(time())
            if pilot_learning:
                self.prune_pilot_checkpoints(db, now)
            if inserted.rowcount == 1:
                if pilot_learning:
                    db.execute("INSERT INTO pilot_windows VALUES (?,?,?)", (*scope, now + _PILOT_CHECKPOINT_SECONDS))
                return "new", None, 0
            stored_mac, stored_hash, result = db.execute(
                "SELECT caller_mac,request_hash,result FROM operations WHERE tenant=? AND operation_id=?", scope,
            ).fetchone()
            if not compare_digest(stored_mac, caller_mac) or stored_hash != request_hash:
                return "conflict", None, 0
            step_count, = db.execute(
                "SELECT count(*) FROM model_steps WHERE tenant=? AND operation_id=?", scope,
            ).fetchone()
            if pilot_learning and result is None and db.execute(
                "DELETE FROM pilot_retries WHERE tenant=? AND operation_id=?", scope,
            ).rowcount == 1:
                return "new", None, step_count
            return "existing", result, step_count

    def reserve_pilot_step(self, scope, logical_step, endpoint, payload):
        request_hash = sha256(payload).digest()
        with self.connect() as db:
            row = db.execute(
                "SELECT pilot_steps.result, pilot_steps.retryable, model_steps.endpoint, model_steps.request_hash "
                "FROM pilot_steps JOIN model_steps USING (tenant, operation_id) "
                "WHERE tenant=? AND operation_id=? AND logical_step=? AND step=physical_step",
                (*scope, logical_step),
            ).fetchone()
            if row:
                result, retryable, previous_endpoint, previous_hash = row
                if previous_endpoint != endpoint or previous_hash != request_hash:
                    return None, None, 0
                if result is not None:
                    return None, result, 0
                if not retryable:
                    return None, None, 0
            physical, = db.execute(
                "SELECT coalesce(max(step), 0) + 1 FROM model_steps WHERE tenant=? AND operation_id=?", scope,
            ).fetchone()
            call_key = str(uuid4())
            db.execute(
                "INSERT INTO model_steps VALUES (?,?,?,?,?,?)", (*scope, physical, call_key, endpoint, request_hash),
            )
            db.execute(
                "INSERT INTO pilot_steps VALUES (?,?,?,?,NULL,0) ON CONFLICT (tenant, operation_id, logical_step) "
                "DO UPDATE SET physical_step=excluded.physical_step, retryable=0",
                (*scope, logical_step, physical),
            )
            return call_key, None, physical

    def checkpoint_pilot_step(self, scope, logical_step, result):
        with self.connect() as db:
            db.execute(
                "UPDATE pilot_steps SET result=? WHERE tenant=? AND operation_id=? AND logical_step=?",
                (result, *scope, logical_step),
            )

    def mark_pilot_retry(self, scope, logical_step=None):
        with self.connect() as db:
            self.prune_pilot_checkpoints(db, int(time()))
            if db.execute("SELECT 1 FROM pilot_windows WHERE tenant=? AND operation_id=?", scope).fetchone() is None:
                return
            if logical_step is not None:
                db.execute(
                    "UPDATE pilot_steps SET retryable=1 WHERE tenant=? AND operation_id=? AND logical_step=? AND result IS NULL",
                    (*scope, logical_step),
                )
            db.execute("INSERT OR IGNORE INTO pilot_retries VALUES (?,?)", scope)

    @staticmethod
    def prune_pilot_checkpoints(db, now):
        for table in ("pilot_steps", "pilot_retries"):
            db.execute(f"DELETE FROM {table} WHERE NOT EXISTS (SELECT 1 FROM pilot_windows "
                       f"WHERE pilot_windows.tenant={table}.tenant AND pilot_windows.operation_id={table}.operation_id "
                       "AND expires_at>?)", (now,))
        db.execute("DELETE FROM pilot_windows WHERE expires_at<=?", (now,))

    def clear_pilot_checkpoints(self, scope):
        with self.connect() as db:
            self._clear_pilot_checkpoints(db, scope)

    @staticmethod
    def _clear_pilot_checkpoints(db, scope):
        for table in ("pilot_steps", "pilot_retries", "pilot_windows"):
            db.execute(f"DELETE FROM {table} WHERE tenant=? AND operation_id=?", scope)

    def reserve_step(self, scope: tuple[str, str], step: int, endpoint: str, payload: bytes, *, idle=False) -> str:
        if idle:
            seed = f"acu-mem-idle-step-v1:{scope[1]}:{step}".encode("ascii")
            call_key = str(UUID(bytes=sha256(seed).digest()[:16], version=4))
        else:
            call_key = str(uuid4())
        with self.connect() as db:
            db.execute(
                "INSERT INTO model_steps (tenant,operation_id,step,call_key,endpoint,request_hash) VALUES (?,?,?,?,?,?)",
                (*scope, step, call_key, endpoint, sha256(payload).digest()),
            )
        return call_key

    def complete(self, scope: tuple[str, str], result: bytes) -> None:
        with self.connect() as db:
            db.execute("UPDATE operations SET result=? WHERE tenant=? AND operation_id=?", (result, *scope))
            self._clear_pilot_checkpoints(db, scope)

    def operation_status(self, scope: tuple[str, str], caller_mac: bytes) -> str | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT caller_mac, result IS NOT NULL, pilot_retries.operation_id IS NOT NULL AND expires_at>? "
                "FROM operations LEFT JOIN pilot_retries USING (tenant, operation_id) "
                "LEFT JOIN pilot_windows USING (tenant, operation_id) WHERE tenant=? AND operation_id=?",
                (int(time()), *scope),
            ).fetchone()
        if row is None:
            return None
        if not compare_digest(row[0], caller_mac):
            return "unavailable"
        return "completed" if row[1] else "retryable" if row[2] else "reserved"

    def find_step(self, scope: tuple[str, str], caller_mac: bytes, step: int) -> str | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT operations.caller_mac, model_steps.call_key FROM operations JOIN model_steps "
                "USING (tenant,operation_id) WHERE tenant=? AND operation_id=? AND step=?",
                (*scope, step),
            ).fetchone()
        return row[1] if row and compare_digest(row[0], caller_mac) else None
