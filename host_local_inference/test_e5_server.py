import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from e5_server import MODEL, Scheduler, create_app


class PressureAdmissionTest(unittest.TestCase):
    def test_high_cpu_allows_request_and_io_memory_pressure_trigger_cooldown(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pressure").mkdir()
            (root / "pressure/cpu").write_text("some avg10=90.00 avg60=90.00 avg300=90.00 total=1000\n")
            (root / "meminfo").write_text("MemAvailable:   10000000 kB\n")
            for resource in ("io", "memory"):
                (root / "pressure" / resource).write_text("full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            gate = root / "enabled"
            gate.touch()
            scheduler = Scheduler(self, gate)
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
                    for resource, high in (("io", 6), ("memory", 3)):
                        with self.subTest(resource=resource):
                            scheduler.cooldown = 0
                            pressure = root / "pressure" / resource
                            pressure.write_text(f"full avg10={high}\n")
                            self.assertEqual(client.post("/v1/embeddings", json=request).status_code, 503)
                            pressure.write_text("full avg10=0\n")
                            self.assertEqual(client.get("/health").json()["status"], "pressure")
                finally:
                    worker.cancel()

    def encode(self, text, role, options, cancelled):
        return [1.0] + [0.0] * 383, 3


if __name__ == "__main__":
    unittest.main()
