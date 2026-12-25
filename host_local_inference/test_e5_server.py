import asyncio
import json
import logging
import threading
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from fastapi import HTTPException

from e5_server import (
    ConcurrencyRejectionLog,
    IO_PRESSURE_AVG10_LIMIT,
    MEMORY_PRESSURE_AVG10_LIMIT,
    MIN_AVAILABLE_MEMORY_KIB,
    Job,
    MODEL,
    Scheduler,
    create_app,
    pressure_trigger,
)


def rejection(record):
    return json.loads(record.getMessage().removeprefix("e5_rejection "))


class PassageAdmissionTest(unittest.IsolatedAsyncioTestCase):
    async def test_adjacent_learning_can_use_passage_after_twelve_texts(self):
        with patch("e5_server.time.monotonic", return_value=100), patch("e5_server.pressure_trigger", return_value=None):
            scheduler = Scheduler(None)
            for batch_size in (8, 4):
                job = scheduler.add("passage", ["first synthetic operation"] * batch_size, 12)
                scheduler.queues["passage"].popleft()
                scheduler.finish(job, 200)
        with patch("e5_server.time.monotonic", return_value=105), patch("e5_server.pressure_trigger", return_value=None):
            self.assertFalse(scheduler.active)
            job = scheduler.add("passage", ["second synthetic operation"], 12)
            self.assertEqual(job.deadline, 117)
            self.assertEqual(list(scheduler.queues["passage"]), [job])

    async def test_passage_queue_bound_and_query_quota_still_apply(self):
        with patch("e5_server.time.monotonic", return_value=100), patch("e5_server.pressure_trigger", return_value=None):
            scheduler = Scheduler(None)
            for _ in range(2):
                scheduler.add("passage", ["synthetic passage"], 12)
            with self.assertRaises(HTTPException) as full:
                scheduler.add("passage", ["synthetic passage"], 12)
            self.assertEqual(full.exception.status_code, 429)
            self.assertEqual(scheduler.counts["queue_rejected"], 1)
            scheduler.add("query", ["synthetic query"] * 2, 1.6)
            scheduler.add("query", ["synthetic query"], 1.6)
            with self.assertRaises(HTTPException) as limited:
                scheduler.add("query", ["synthetic query"], 1.6)
            self.assertEqual(limited.exception.status_code, 429)
            self.assertEqual(scheduler.counts["query_rate_limited"], 1)

    async def test_query_refills_two_texts_per_second_and_caps_at_three(self):
        with patch("e5_server.time.monotonic", return_value=100) as clock, patch("e5_server.pressure_trigger", return_value=None):
            scheduler = Scheduler(None)
            for now, texts, expected in ((100, 2, 200), (100, 1, 200), (100.4, 1, 429), (100.5, 1, 200),
                                         (100.9, 1, 429), (101, 1, 200), (110, 2, 200), (110, 1, 200), (110, 1, 429)):
                with self.subTest(now=now, texts=texts):
                    clock.return_value = now
                    if expected == 200:
                        job = scheduler.add("query", ["fixture"] * texts, 1.6)
                        scheduler.queues["query"].popleft()
                        scheduler.finish(job, 200)
                    else:
                        with self.assertRaises(HTTPException) as limited:
                            scheduler.add("query", ["fixture"] * texts, 1.6)
                        self.assertEqual(limited.exception.status_code, expected)

    async def test_query_finishes_while_passage_runs_and_cancellation_is_isolated(self):
        started = threading.Event()
        release = threading.Event()

        class FixtureModel:
            def encode(self, text, role, options, cancelled):
                if role == "passage":
                    started.set()
                    release.wait(3)
                return [1.0] + [0.0] * 383, 3

        with patch("e5_server.pressure_trigger", return_value=None):
            scheduler = Scheduler(FixtureModel())
            expired = scheduler.add("passage", ["expired fixture"], 0)
            passage = scheduler.add("passage", ["passage fixture"], 12)
            workers = [asyncio.create_task(scheduler.work(role)) for role in scheduler.queues]
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 1))
                self.assertEqual(await expired.result, (504, None))
                query = scheduler.add("query", ["first", "second"], 1.6)
                status, result = await asyncio.wait_for(query.result, 1)
                self.assertEqual((status, result["usage"]["total_tokens"]), (200, 6))
                self.assertFalse(passage.result.done())
                scheduler.cancel(passage, "disconnect", 499)
                self.assertTrue(passage.options.terminate)
                self.assertEqual(await passage.result, (499, None))
                self.assertEqual(scheduler.counts["disconnect_running"], 1)
            finally:
                release.set()
                for worker in workers:
                    worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)

    async def test_queued_pressure_and_shutdown_each_log_one_503(self):
        with patch("e5_server.pressure_trigger", return_value=None):
            scheduler = Scheduler(None)
            queued = scheduler.add("query", ["queued-payload-fixture"], 1.6)
            retiring = scheduler.add("passage", ["retiring-payload-fixture"], 12)
        with patch("e5_server.pressure_trigger", return_value=("mem_available_kib", 2)):
            with self.assertLogs("uvicorn.error.acu-mem-e5", level="WARNING") as logs:
                scheduler.cancel(retiring, "shutdown", 503)
                worker = asyncio.create_task(scheduler.work("query"))
                try:
                    self.assertEqual(await asyncio.wait_for(queued.result, 1), (503, None))
                finally:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
        self.assertEqual(await retiring.result, (503, None))
        shutdown, dispatch = map(rejection, logs.records)
        self.assertEqual((shutdown["stage"], shutdown["gate"], shutdown["reason"]), ("shutdown", "lifecycle", "shutdown"))
        self.assertEqual((dispatch["stage"], dispatch["gate"], dispatch["reason"]),
                         ("dispatch", "mem_available_kib", "pressure_limit"))
        self.assertEqual(dispatch["trigger_value"], 2)
        self.assertEqual(shutdown["query_queued"], 1)
        self.assertEqual(dispatch["query_queued"], 0)
        self.assertNotIn("payload-fixture", "\n".join(logs.output))


class PressureAdmissionTest(unittest.TestCase):
    def test_pressure_does_not_cancel_inflight_job(self):
        async def exercise():
            scheduler = Scheduler(None)
            job = Job(
                "query",
                ["synthetic reference"],
                200,
                asyncio.get_running_loop().create_future(),
            )
            scheduler.active.add(job)
            with patch("e5_server.pressure_trigger", return_value=("io_psi_full_avg10", 13)):
                watcher = asyncio.create_task(scheduler.watch())
                try:
                    await asyncio.sleep(0.3)
                finally:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
            self.assertIn(job, scheduler.active)
            self.assertFalse(job.cancelled.is_set())
            self.assertFalse(job.result.done())

        asyncio.run(exercise())

    def test_high_cpu_allows_request_and_io_memory_pressure_trigger_cooldown(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pressure").mkdir()
            (root / "pressure/cpu").write_text("some avg10=90.00 avg60=90.00 avg300=90.00 total=1000\n")
            (root / "meminfo").write_text("MemAvailable:   10000000 kB\n")
            for resource in ("io", "memory"):
                (root / "pressure" / resource).write_text("full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            (root / "cpu.stat").write_text("usage_usec 1\nnr_throttled 12\nthrottled_usec 4050\n")
            (root / "memory.current").write_text("524288000\n")
            scheduler = Scheduler(self, cgroup=root)
            app = create_app(scheduler)
            proc_open = Path.open

            def open_fixture(path, *args, **kwargs):
                if path.is_relative_to("/proc"):
                    path = root / path.relative_to("/proc")
                return proc_open(path, *args, **kwargs)

            with patch.object(Path, "open", open_fixture), TestClient(app) as client:
                worker = client.portal.start_task_soon(scheduler.work, "query")
                try:
                    request = {"model": MODEL, "input_type": "query", "input": ["synthetic reference"]}
                    response = client.post("/v1/embeddings", json=request)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(len(response.json()["data"][0]["embedding"]), 384)
                    for resource, high in (("io", IO_PRESSURE_AVG10_LIMIT + 1),
                                           ("memory", MEMORY_PRESSURE_AVG10_LIMIT + 1)):
                        with self.subTest(resource=resource):
                            scheduler.cooldown = 0
                            pressure = root / "pressure" / resource
                            pressure.write_text(f"full avg10={high}\n")
                            with self.assertLogs("uvicorn.error.acu-mem-e5", level="WARNING") as logs:
                                self.assertEqual(client.post("/v1/embeddings", json=request,
                                                             headers={"Authorization": "secret-fixture"}).status_code, 503)
                                pressure.write_text("full avg10=0\n")
                                self.assertEqual(client.get("/health").json()["status"], "pressure")
                                self.assertEqual(client.post("/v1/embeddings", json=request).status_code, 503)
                            rejected, cooldown = map(rejection, logs.records)
                            for event in (rejected, cooldown):
                                self.assertEqual(event["stage"], "admission")
                                self.assertEqual(event["gate"], f"{resource}_psi_full_avg10")
                                self.assertEqual(event["trigger_value"], high)
                                self.assertEqual(event["status"], 503)
                                self.assertEqual(event["cgroup"], {"cpu_nr_throttled": 12, "cpu_throttled_usec": 4050,
                                                                   "memory_current_bytes": 524288000})
                                self.assertIsNotNone(datetime.fromisoformat(event["timestamp"]).utcoffset())
                                self.assertGreater(event["cooldown_remaining_ms"], 0)
                            self.assertEqual(rejected["reason"], "pressure_limit")
                            self.assertEqual(cooldown["reason"], "pressure_cooldown")
                            self.assertNotIn("synthetic reference", "\n".join(logs.output))
                            self.assertNotIn("secret-fixture", "\n".join(logs.output))
                finally:
                    worker.cancel()

    def test_pressure_thresholds_accept_boundary_and_reject_beyond_it(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pressure").mkdir()
            (root / "meminfo").write_text(f"MemAvailable:   {MIN_AVAILABLE_MEMORY_KIB} kB\n")
            proc_open = Path.open

            def open_fixture(path, *args, **kwargs):
                if path.is_relative_to("/proc"):
                    path = root / path.relative_to("/proc")
                return proc_open(path, *args, **kwargs)

            def set_pressure(resource, value):
                for name in ("memory", "io"):
                    (root / "pressure" / name).write_text(
                        f"full avg10={value if name == resource else 0}\n"
                    )

            with patch.object(Path, "open", open_fixture):
                for resource, limit in (("memory", MEMORY_PRESSURE_AVG10_LIMIT),
                                         ("io", IO_PRESSURE_AVG10_LIMIT)):
                    with self.subTest(resource=resource, side="boundary"):
                        set_pressure(resource, limit)
                        self.assertIsNone(pressure_trigger())
                    with self.subTest(resource=resource, side="above"):
                        set_pressure(resource, limit + 0.01)
                        self.assertEqual(pressure_trigger(), (f"{resource}_psi_full_avg10", limit + 0.01))

                for available in (MIN_AVAILABLE_MEMORY_KIB, MIN_AVAILABLE_MEMORY_KIB - 1):
                    with self.subTest(available=available):
                        (root / "pressure/memory").write_text("full avg10=0\n")
                        (root / "pressure/io").write_text("full avg10=0\n")
                        (root / "meminfo").write_text(f"MemAvailable:   {available} kB\n")
                        expected = ("mem_available_kib", available) if available < MIN_AVAILABLE_MEMORY_KIB else None
                        self.assertEqual(pressure_trigger(), expected)

                for sample in ("full avg10=nan\n", "full\n", "some avg10=2\n"):
                    (root / "pressure/memory").write_text(sample)
                    self.assertEqual(pressure_trigger(), ("memory_psi_full_avg10", None))
                (root / "pressure/memory").unlink()
                self.assertEqual(pressure_trigger(), ("memory_psi_full_avg10", None))

    def test_unavailable_pressure_sample_rejects_and_logs_failed_gate(self):
        with patch("e5_server.pressure_trigger", return_value=("io_psi_full_avg10", None)):
            scheduler = Scheduler(None)
            with self.assertLogs("uvicorn.error.acu-mem-e5", level="WARNING") as logs:
                with self.assertRaises(HTTPException) as closed:
                    scheduler.add("passage", ["fixture"], 12)
        self.assertEqual(closed.exception.status_code, 503)
        event = rejection(logs.records[0])
        self.assertEqual(event["gate"], "io_psi_full_avg10")
        self.assertEqual(event["reason"], "pressure_sample_unavailable")
        self.assertIsNone(event["trigger_value"])

    def test_uvicorn_concurrency_warning_identifies_pre_asgi_503(self):
        record = logging.LogRecord("uvicorn.error", logging.WARNING, "", 0, "Exceeded concurrency limit.", (), None)
        self.assertTrue(ConcurrencyRejectionLog(Scheduler(None)).filter(record))
        event = rejection(record)
        self.assertEqual((event["status"], event["stage"], event["gate"], event["reason"]),
                         (503, "transport", "transport", "concurrency_limit"))
        self.assertEqual(event["query_text_tokens_available"], 3)
        self.assertEqual(event["active"], 0)

    def encode(self, text, role, options, cancelled):
        return [1.0] + [0.0] * 383, 3


if __name__ == "__main__":
    unittest.main()
