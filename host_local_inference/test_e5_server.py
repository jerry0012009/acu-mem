import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from fastapi import HTTPException

from e5_server import (
    IO_PRESSURE_AVG10_LIMIT,
    MEMORY_PRESSURE_AVG10_LIMIT,
    MIN_AVAILABLE_MEMORY_KIB,
    Job,
    MODEL,
    Scheduler,
    create_app,
    under_pressure,
)


class PassageAdmissionTest(unittest.IsolatedAsyncioTestCase):
    async def test_adjacent_learning_can_use_passage_after_twelve_texts(self):
        with patch("e5_server.time.monotonic", return_value=100), patch("e5_server.under_pressure", return_value=False):
            scheduler = Scheduler(None)
            for batch_size in (8, 4):
                job = scheduler.add("passage", ["first synthetic operation"] * batch_size, 12)
                scheduler.queues["passage"].popleft()
                scheduler.finish(job, 200)
        with patch("e5_server.time.monotonic", return_value=105), patch("e5_server.under_pressure", return_value=False):
            self.assertFalse(scheduler.active)
            job = scheduler.add("passage", ["second synthetic operation"], 12)
            self.assertEqual(job.deadline, 117)
            self.assertEqual(list(scheduler.queues["passage"]), [job])

    async def test_passage_queue_bound_and_query_quota_still_apply(self):
        with patch("e5_server.time.monotonic", return_value=100), patch("e5_server.under_pressure", return_value=False):
            scheduler = Scheduler(None)
            for _ in range(2):
                scheduler.add("passage", ["synthetic passage"], 12)
            with self.assertRaises(HTTPException) as full:
                scheduler.add("passage", ["synthetic passage"], 12)
            self.assertEqual(full.exception.status_code, 429)
            self.assertEqual(scheduler.counts["queue_rejected"], 1)
            scheduler.add("query", ["synthetic query"] * 2, 1.6)
            with self.assertRaises(HTTPException) as limited:
                scheduler.add("query", ["synthetic query"], 1.6)
            self.assertEqual(limited.exception.status_code, 429)
            self.assertEqual(scheduler.counts["query_rate_limited"], 1)

    async def test_query_priority_and_passage_deadline_still_apply(self):
        order = []

        class FixtureModel:
            def encode(self, text, role, options, cancelled):
                order.append(text)
                return [1.0] + [0.0] * 383, 3

        with patch("e5_server.under_pressure", return_value=False):
            scheduler = Scheduler(FixtureModel())
            expired = scheduler.add("passage", ["expired fixture"], 0)
            passage = scheduler.add("passage", ["passage fixture"], 12)
            query = scheduler.add("query", ["query fixture"], 1.6)
            worker = asyncio.create_task(scheduler.work())
            try:
                results = await asyncio.wait_for(asyncio.gather(expired.result, passage.result, query.result), 3)
                self.assertEqual([status for status, _ in results], [504, 200, 200])
                self.assertEqual(order, ["query fixture", "passage fixture"])
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)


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
            with patch("e5_server.under_pressure", return_value=True):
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
            scheduler = Scheduler(self)
            app = create_app(scheduler)
            proc_open = Path.open

            def open_fixture(path, *args, **kwargs):
                if path.is_relative_to("/proc"):
                    path = root / path.relative_to("/proc")
                return proc_open(path, *args, **kwargs)

            with patch.object(Path, "open", open_fixture), TestClient(app) as client:
                worker = client.portal.start_task_soon(scheduler.work)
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
                            self.assertEqual(client.post("/v1/embeddings", json=request).status_code, 503)
                            pressure.write_text("full avg10=0\n")
                            self.assertEqual(client.get("/health").json()["status"], "pressure")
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
                        self.assertFalse(under_pressure())
                    with self.subTest(resource=resource, side="above"):
                        set_pressure(resource, limit + 0.01)
                        self.assertTrue(under_pressure())

                for available, expected in ((MIN_AVAILABLE_MEMORY_KIB, False),
                                            (MIN_AVAILABLE_MEMORY_KIB - 1, True)):
                    with self.subTest(available=available):
                        (root / "pressure/memory").write_text("full avg10=0\n")
                        (root / "pressure/io").write_text("full avg10=0\n")
                        (root / "meminfo").write_text(f"MemAvailable:   {available} kB\n")
                        self.assertEqual(under_pressure(), expected)

    def encode(self, text, role, options, cancelled):
        return [1.0] + [0.0] * 383, 3


if __name__ == "__main__":
    unittest.main()
