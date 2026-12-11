import asyncio
import hashlib
import json
import logging
import os
import socket
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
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
LOG = logging.getLogger("acu-mem-e5")


class Model:
    def __init__(self, directory):
        for name, expected in DIGESTS.items():
            with (directory / name).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise RuntimeError(f"unexpected digest for {name}")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(directory / "model_uint8.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.names = {item.name for item in self.session.get_inputs()}

    def encode(self, text, role, options, cancelled):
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


def under_pressure():
    for resource, kind, maximum in (("cpu", "some", 35), ("memory", "full", 2), ("io", "full", 5)):
        with Path("/proc/pressure", resource).open() as source:
            line = next(line for line in source if line.startswith(kind + " "))
        if float(line.split()[1].split("=")[1]) > maximum:
            return True
    with Path("/proc/meminfo").open() as source:
        available = next(int(line.split()[1]) for line in source if line.startswith("MemAvailable:"))
    return available < 8000 * 1024


def lease_open(gate):
    try:
        return 0 <= time.time() - gate.stat().st_mtime < 86400
    except FileNotFoundError:
        return False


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
    def __init__(self, model, gate):
        self.model = model
        self.gate = gate
        self.active = set()
        self.current = None
        self.ready = asyncio.Event()
        self.queues = {"query": deque(), "passage": deque()}
        self.counts = Counter()
        self.cooldown = 0.0
        self.buckets = {"query": (2.0, time.monotonic()), "passage": (12.0, time.monotonic())}

    def status(self):
        if not lease_open(self.gate):
            return "closed"
        now = time.monotonic()
        try:
            pressure = under_pressure()
        except (OSError, ValueError, StopIteration):
            pressure = True
        if pressure:
            if self.cooldown <= now:
                self.counts["pressure_events"] += 1
            self.cooldown = now + 30
        return "pressure" if now < self.cooldown else "open"

    def add(self, role, texts, budget):
        status = self.status()
        if status != "open":
            self.counts[status + "_rejected"] += 1
            raise HTTPException(503)
        capacity = 4 if role == "query" else 2
        if sum(job.role == role for job in self.active) >= capacity:
            self.counts["queue_rejected"] += 1
            raise HTTPException(429)
        limit, seconds = (2, 8) if role == "query" else (12, 10)
        now = time.monotonic()
        available, updated = self.buckets[role]
        available = min(limit, available + (now - updated) / seconds)
        if available < len(texts):
            self.counts[role + "_rate_limited"] += 1
            raise HTTPException(429)
        self.buckets[role] = (available - len(texts), now)
        job = Job(role, texts, now + budget, asyncio.get_running_loop().create_future())
        self.active.add(job)
        self.queues[role].append(job)
        self.ready.set()
        return job

    def finish(self, job, code, value=None):
        self.active.discard(job)
        if not job.result.done():
            job.result.set_result((code, value))

    def cancel(self, job, reason, code):
        if job not in self.active:
            return
        job.cancelled.set()
        if self.current is job:
            self.counts[reason + "_running"] += 1
            if job.options is not None:
                job.options.terminate = True
        else:
            self.counts[reason + "_queued"] += 1
            if job in self.queues[job.role]:
                self.queues[job.role].remove(job)
        self.finish(job, code)

    async def watch(self):
        while True:
            await asyncio.sleep(0.25)
            if self.active and (status := self.status()) != "open":
                for job in tuple(self.active):
                    self.cancel(job, status, 503)

    async def work(self):
        while True:
            await self.ready.wait()
            queue = self.queues["query"] or self.queues["passage"]
            if not queue:
                self.ready.clear()
                continue
            job = queue.popleft()
            if time.monotonic() >= job.deadline:
                self.cancel(job, "expired", 504)
                continue
            status = self.status()
            if status != "open":
                self.cancel(job, status, 503)
                continue
            self.current = job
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
                self.current = None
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


async def serve(directory, gate, socket_path):
    model = Model(directory)
    model.encode("synthetic warmup", "query", ort.RunOptions(), threading.Event())
    scheduler = Scheduler(model, gate)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        if socket_path.is_socket():
            socket_path.unlink()
        listener.bind(str(socket_path))
        os.chmod(socket_path, 0o600)
        worker = asyncio.create_task(scheduler.work())
        guard = asyncio.create_task(scheduler.watch())
        app = create_app(scheduler)
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, limit_concurrency=16, timeout_keep_alive=1,
                                              timeout_graceful_shutdown=3, ws="none"))
        try:
            await server.serve(sockets=[listener])
        finally:
            for job in tuple(scheduler.active):
                scheduler.cancel(job, "shutdown", 503)
            worker.cancel()
            guard.cancel()
            await asyncio.gather(worker, guard, return_exceptions=True)
            socket_path.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    arguments = parser.parse_args()
    asyncio.run(serve(arguments.model_dir, arguments.gate, arguments.socket))
