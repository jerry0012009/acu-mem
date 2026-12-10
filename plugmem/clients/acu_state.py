"""Persistent reservations for ACU operations and their model steps."""
from __future__ import annotations

import os
import sqlite3
import stat
from contextlib import closing, contextmanager
from hashlib import sha256
from hmac import compare_digest, digest
from uuid import uuid4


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
            """)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5, uri=False)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    @staticmethod
    def caller_mac(service_key: str, tenant: str, bearer: str) -> bytes:
        return digest(service_key.encode("ascii"), f"plugmem-caller-v1\n{tenant}\n{bearer}".encode("ascii"), "sha256")

    def begin(
        self, scope: tuple[str, str], caller_mac: bytes, request_hash: bytes,
    ) -> tuple[str, bytes | None, int]:
        with self.connect() as db:
            inserted = db.execute(
                "INSERT INTO operations (tenant,operation_id,caller_mac,request_hash) VALUES (?,?,?,?) "
                "ON CONFLICT (tenant,operation_id) DO NOTHING", (*scope, caller_mac, request_hash),
            )
            if inserted.rowcount == 1:
                return "new", None, 0
            stored_mac, stored_hash, result = db.execute(
                "SELECT caller_mac,request_hash,result FROM operations WHERE tenant=? AND operation_id=?", scope,
            ).fetchone()
            if not compare_digest(stored_mac, caller_mac) or stored_hash != request_hash:
                return "conflict", None, 0
            step_count, = db.execute(
                "SELECT count(*) FROM model_steps WHERE tenant=? AND operation_id=?", scope,
            ).fetchone()
            return "existing", result, step_count

    def reserve_step(self, scope: tuple[str, str], step: int, endpoint: str, payload: bytes) -> str:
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

    def operation_status(self, scope: tuple[str, str], caller_mac: bytes) -> str | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT caller_mac, result IS NOT NULL FROM operations WHERE tenant=? AND operation_id=?", scope,
            ).fetchone()
        if row and compare_digest(row[0], caller_mac):
            return "completed" if row[1] else "reserved"
        return None

    def find_step(self, scope: tuple[str, str], caller_mac: bytes, step: int) -> str | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT operations.caller_mac, model_steps.call_key FROM operations JOIN model_steps "
                "USING (tenant,operation_id) WHERE tenant=? AND operation_id=? AND step=?",
                (*scope, step),
            ).fetchone()
        return row[1] if row and compare_digest(row[0], caller_mac) else None
