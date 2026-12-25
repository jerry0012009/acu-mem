import asyncio
import hashlib
import json
import logging
import math
import os
import socket
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from tokenizers import Tokenizer


MODEL = "local/multilingual-e5-small-u8-761b726d"
DIGESTS = {
    "model_uint8.onnx": "ee13574a23e4384619a172d4c0c8c6b825528fde30258c56130d5e3efcc9c8f1",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
LOG = logging.getLogger("uvicorn.error.acu-mem-e5")
MEMORY_PRESSURE_AVG10_LIMIT = 5
IO_PRESSURE_AVG10_LIMIT = 12
MIN_AVAILABLE_MEMORY_KIB = 4096 * 1024
QUERY_BURST_TEXTS = 3
QUERY_REFILL_TEXTS_PER_SECOND = 2
PRESSURE_COOLDOWN_SECONDS = 30


class Model:
    def __init__(self, directory):
        for name, expected in DIGESTS.items():
            with (directory / name).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise RuntimeError(f"unexpected digest for {name}")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer_lock = threading.Lock()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(directory / "model_uint8.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.names = {item.name for item in self.session.get_inputs()}

    def encode(self, text, role, options, cancelled):
        with self.tokenizer_lock:
            self.tokenizer.enable_truncation(128 if role == "query" else 512)
            tokens = self.tokenizer.encode(f"{role}: {text}").ids
        if cancelled.is_set():
            return None
        ids = np.asarray([tokens], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        output = self.session.run(["last_hidden_state"], {key: value for key, value in feed.items() if key in self.names},
                                  run_options=options)[0]
        vector = output[0].mean(axis=0)
        vector /= np.linalg.norm(vector)
        if vector.shape != (384,) or not np.isfinite(vector).all():
            raise ValueError("invalid embedding")
        return vector.tolist(), len(tokens)


def pressure_trigger() -> tuple[str, float | int | None] | None:
    """Return the first closed gate and its value, or a missing sample."""
    try:
        for resource, maximum in (("memory", MEMORY_PRESSURE_AVG10_LIMIT), ("io", IO_PRESSURE_AVG10_LIMIT)):
            gate = f"{resource}_psi_full_avg10"
            with Path("/proc/pressure", resource).open() as source:
                line = next(line for line in source if line.startswith("full "))
            value = float(line.split()[1].split("=")[1])
            if not math.isfinite(value) or value < 0:
                return gate, None
            if value > maximum:
                return gate, value
        gate = "mem_available_kib"
        with Path("/proc/meminfo").open() as source:
            available = next(int(line.split()[1]) for line in source if line.startswith("MemAvailable:"))
        if available < MIN_AVAILABLE_MEMORY_KIB:
            return gate, available
    except (OSError, ValueError, StopIteration, IndexError):
        return gate, None
    return None


def service_cgroup() -> Path | None:
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::/"):
                return Path("/sys/fs/cgroup") / line.removeprefix("0::/")
    except OSError:
        pass
    return None


def cgroup_metrics(path: Path | None) -> dict[str, int | None]:
    metrics = {"cpu_nr_throttled": None, "cpu_throttled_usec": None, "memory_current_bytes": None}
    if path is not None:
        try:
            stats = dict(line.split() for line in (path / "cpu.stat").read_text().splitlines())
            metrics["cpu_nr_throttled"] = int(stats["nr_throttled"])
            metrics["cpu_throttled_usec"] = int(stats["throttled_usec"])
        except (OSError, ValueError, KeyError):
            pass
        try:
            metrics["memory_current_bytes"] = int((path / "memory.current").read_text())
        except (OSError, ValueError):
            pass
    return metrics


@dataclass(eq=False)
class Job:
    role: str
    texts: list[str]
    deadline: float
    result: asyncio.Future
    vectors: list = field(default_factory=list)
    tokens: int = 0
    options: object = None
    cancelled: threading.Event = field(default_factory=threading.Event)


class Scheduler:
    def __init__(self, model, cgroup: Path | None = None):
        self.model = model
        self.cgroup = cgroup
        self.active = set()
        self.queues = {"query": deque(), "passage": deque()}
        self.ready = {role: asyncio.Event() for role in self.queues}
        self.counts = Counter()
        self.cooldown = 0.0
        self.last_pressure_trigger = None
        self.pressure_active = False
        self.query_bucket = (float(QUERY_BURST_TEXTS), time.monotonic())

    def status(self):
        now = time.monotonic()
        trigger = pressure_trigger()
        self.pressure_active = trigger is not None
        if trigger is not None:
            self.last_pressure_trigger = trigger
            if self.cooldown <= now:
                self.counts["pressure_events"] += 1
            self.cooldown = now + PRESSURE_COOLDOWN_SECONDS
        return "pressure" if now < self.cooldown else "open"

    def query_tokens(self, now):
        available, updated = self.query_bucket
        return min(QUERY_BURST_TEXTS, available + (now - updated) * QUERY_REFILL_TEXTS_PER_SECOND)

    def rejection_log(self, stage: str, role: str | None = None) -> str:
        now = time.monotonic()
        event = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "status": 503,
            "stage": stage,
            "role": role,
            "query_queued": len(self.queues["query"]),
            "passage_queued": len(self.queues["passage"]),
            "active": len(self.active),
            "query_text_tokens_available": round(self.query_tokens(now), 3),
            "cgroup": cgroup_metrics(self.cgroup),
        }
        if stage in ("admission", "dispatch"):
            gate, value = self.last_pressure_trigger
            if not self.pressure_active:
                reason = "pressure_cooldown"
            else:
                reason = "pressure_sample_unavailable" if value is None else "pressure_limit"
            event.update(gate=gate, reason=reason, trigger_value=value,
                         cooldown_remaining_ms=max(0, round((self.cooldown - now) * 1000)))
        elif stage == "transport":
            event.update(gate="transport", reason="concurrency_limit")
        else:
            event.update(gate="lifecycle", reason="shutdown")
        return "e5_rejection " + json.dumps(event, separators=(",", ":"))

    def add(self, role, texts, budget):
        status = self.status()
        if status != "open":
            self.counts[status + "_rejected"] += 1
            LOG.warning(self.rejection_log("admission", role))
            raise HTTPException(503)
        capacity = 4 if role == "query" else 2
        if sum(job.role == role for job in self.active) >= capacity:
            self.counts["queue_rejected"] += 1
            raise HTTPException(429)
        now = time.monotonic()
        if role == "query":
            available = self.query_tokens(now)
            if available < len(texts):
                self.counts["query_rate_limited"] += 1
                raise HTTPException(429)
            self.query_bucket = (available - len(texts), now)
        job = Job(role, texts, now + budget, asyncio.get_running_loop().create_future())
        self.active.add(job)
        self.queues[role].append(job)
        self.ready[role].set()
        return job

    def finish(self, job, code, value=None):
        self.active.discard(job)
        if not job.result.done():
            job.result.set_result((code, value))

    def cancel(self, job, reason, code):
        if job not in self.active:
            return
        if code == 503:
            LOG.warning(self.rejection_log("dispatch" if reason == "pressure" else "shutdown", job.role))
        job.cancelled.set()
        if job.options is not None:
            self.counts[reason + "_running"] += 1
            job.options.terminate = True
        else:
            self.counts[reason + "_queued"] += 1
            if job in self.queues[job.role]:
                self.queues[job.role].remove(job)
        self.finish(job, code)

    async def watch(self):
        while True:
            await asyncio.sleep(0.25)
            self.status()

    async def work(self, role):
        queue = self.queues[role]
        ready = self.ready[role]
        while True:
            await ready.wait()
            if not queue:
                ready.clear()
                continue
            job = queue.popleft()
            if time.monotonic() >= job.deadline:
                self.cancel(job, "expired", 504)
                continue
            status = self.status()
            if status != "open":
                self.cancel(job, status, 503)
                continue
            job.options = ort.RunOptions()
            try:
                value = await asyncio.to_thread(self.model.encode, job.texts[len(job.vectors)], job.role,
                                                job.options, job.cancelled)
            except Exception as error:
                if job.cancelled.is_set():
                    self.counts["onnx_terminated"] += 1
                else:
                    LOG.error("embedding inference failed (%s)", type(error).__name__)
                    self.finish(job, 502)
                continue
            finally:
                job.options = None
            if job.cancelled.is_set():
                self.counts["completed_after_cancel"] += 1
                continue
            if time.monotonic() >= job.deadline:
                self.cancel(job, "expired", 504)
                continue
            vector, tokens = value
            job.vectors.append(vector)
            job.tokens += tokens
            if len(job.vectors) < len(job.texts):
                self.queues[job.role].append(job)
                continue
            self.counts[job.role + "_completed"] += 1
            self.finish(job, 200, {"model": MODEL,
                                   "data": [{"index": index, "embedding": vector} for index, vector in enumerate(job.vectors)],
                                   "usage": {"prompt_tokens": job.tokens, "completion_tokens": 0, "total_tokens": job.tokens}})


async def disconnected(request):
    while (await request.receive())["type"] != "http.disconnect":
        pass


def create_app(scheduler):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health():
        return {"model": MODEL, "status": scheduler.status(), "active": len(scheduler.active),
                "counts": dict(scheduler.counts)}

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        body = bytearray()
        try:
            async with asyncio.timeout(0.5):
                async for part in request.stream():
                    body.extend(part)
                    if len(body) > 96 * 1024:
                        raise HTTPException(413)
        except TimeoutError:
            raise HTTPException(408) from None
        try:
            payload = json.loads(body)
            role, texts = payload["input_type"], payload["input"]
            if (payload["model"] != MODEL or role not in ("query", "passage") or not isinstance(texts, list)
                    or not 1 <= len(texts) <= (2 if role == "query" else 8)
                    or not all(isinstance(text, str) and 0 < len(text) <= 8192 for text in texts)):
                raise ValueError
        except (TypeError, KeyError, ValueError, RecursionError):
            raise HTTPException(400) from None
        seconds = 1.6 if role == "query" else 12
        job = scheduler.add(role, texts, seconds)
        watcher = asyncio.create_task(disconnected(request))
        try:
            done, _ = await asyncio.wait({watcher, job.result}, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                scheduler.cancel(job, "disconnect", 499)
                raise HTTPException(499)
            if job.result not in done:
                scheduler.cancel(job, "expired", 504)
                raise HTTPException(504)
            status, result = job.result.result()
            if status != 200:
                raise HTTPException(status)
            return result
        finally:
            if job in scheduler.active:
                scheduler.cancel(job, "disconnect", 499)
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

    return app


class ConcurrencyRejectionLog(logging.Filter):
    def __init__(self, scheduler):
        super().__init__()
        self.scheduler = scheduler

    def filter(self, record):
        # Uvicorn emits this warning when it serves a 503 before calling ASGI.
        if record.msg == "Exceeded concurrency limit.":
            record.msg = self.scheduler.rejection_log("transport")
            record.args = ()
        return True


async def serve(directory, socket_path):
    model = Model(directory)
    model.encode("synthetic warmup", "query", ort.RunOptions(), threading.Event())
    scheduler = Scheduler(model, service_cgroup())
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        if socket_path.is_socket():
            socket_path.unlink()
        listener.bind(str(socket_path))
        os.chmod(socket_path, 0o600)
        workers = [asyncio.create_task(scheduler.work(role)) for role in scheduler.queues]
        guard = asyncio.create_task(scheduler.watch())
        app = create_app(scheduler)
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, limit_concurrency=16, timeout_keep_alive=1,
                                              timeout_graceful_shutdown=3, ws="none"))
        transport_log = logging.getLogger("uvicorn.error")
        concurrency_log = ConcurrencyRejectionLog(scheduler)
        transport_log.addFilter(concurrency_log)
        try:
            await server.serve(sockets=[listener])
        finally:
            transport_log.removeFilter(concurrency_log)
            for job in tuple(scheduler.active):
                scheduler.cancel(job, "shutdown", 503)
            for worker in workers:
                worker.cancel()
            guard.cancel()
            await asyncio.gather(*workers, guard, return_exceptions=True)
            socket_path.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    arguments = parser.parse_args()
    asyncio.run(serve(arguments.model_dir, arguments.socket))
