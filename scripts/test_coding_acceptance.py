import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen


DIRECTORY = Path(__file__).resolve().parent
DRIVER = runpy.run_path(str(DIRECTORY / "run-coding-acceptance.py"))
Fixture = runpy.run_path(str(DIRECTORY / "check-coding-hooks.py"))["Fixture"]
Relay = DRIVER["Relay"]
AcceptanceError = DRIVER["AcceptanceError"]
CALLER = {"ordinary_token": "sk-" + "o" * 48, "memory_token": "sk-" + "o" * 48, "tenant_key": "t" * 40}
LOCAL = {"ordinary_token": "local-ordinary", "memory_token": "q" * 48, "tenant_key": "k" * 32}
HEALTH = {"status": "ok", "llm_available": True, "embedding_available": True, "chroma_available": True}


class Model(Fixture):
    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        assert self.headers["Authorization"] == f"Bearer {CALLER['ordinary_token']}"
        assert self.headers["X-ACU-Mem-Service-Key"] is None
        assert self.headers["X-ACU-Disable-Private"] is None
        assert self.headers["X-ACU-Disable-Judge"] is None
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        assert all(value not in json.dumps(body) for value in CALLER.values())
        if self.path.startswith("/v1/messages/count_tokens"):
            self.reply({"input_tokens": 100})
        elif self.path.startswith("/v1/messages"):
            assert self.headers["X-API-Key"] == CALLER["ordinary_token"]
            self.messages(body)
        elif self.path == "/v1/responses":
            assert self.headers["X-API-Key"] is None
            self.openai_responses(body)
        else:
            self.send_error(404)

    def send_response(self, code, message=None):
        super().send_response(code, message)
        self.send_header("X-Oneapi-Request-Id", "test-correlation-" + str(self.server.model_calls))
        self.send_header("X-Secret-Echo", CALLER["ordinary_token"])

    def next_output(self, body):
        self.server.model_calls += 1
        serialized = json.dumps(body)
        marker = re.search(r"blue-[0-9a-f]{10}", serialized)
        if "<plugmem-recall " in serialized and marker:
            return "text", marker[0]
        if "CONTEXT CHECKPOINT COMPACTION" in serialized or "Please provide a detailed summary" in serialized or "summarize the conversation" in serialized.lower():
            return "text", "Compaction summary: revision was verified."
        if self.server.model_calls == 1:
            return "tool", DRIVER["INITIAL_COMMAND"]
        if marker:
            if f"{marker[0]}\\n" in serialized and "[" in serialized:
                return "text", "Verified the corrected identifier."
            return "tool", f"printf '{marker[0]}\\n' > result.txt; cat result.txt"
        if self.server.kind == "codex":
            return "tool", DRIVER["READ_COMMAND"]
        return "text", "Initial red verified."


class Memory(Fixture):
    def auth(self):
        assert self.headers["Authorization"] == f"Bearer {CALLER['memory_token']}"
        assert self.headers["X-API-Key"] == CALLER["tenant_key"]
        assert self.headers["X-ACU-Mem-Service-Key"] is None

    def do_GET(self):
        if self.path == "/api/v1/health":
            assert self.headers["Authorization"] is None and self.headers["X-API-Key"] is None
            self.server.health_requests += 1
            return self.reply(HEALTH)
        self.auth()
        if not self.server.created:
            return self.send_error(404)
        self.reply({"stats": {"semantic": int(bool(self.server.marker))}})

    def do_POST(self):
        self.auth()
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        assert all(value.encode() not in raw for value in CALLER.values())
        body = json.loads(raw)
        self.server.requests.append((self.path, self.headers.get("Idempotency-Key"), body))
        if self.path == "/api/v1/graphs":
            assert re.fullmatch(r"coding-acceptance-[0-9a-f]{32}", body["graph_id"])
            self.server.created = True
            self.reply({"stats": {}})
        elif self.path.endswith("/extract"):
            window = body["candidates"][0]["window"]
            marker = re.search(r"blue-[0-9a-f]{10}", window)
            assert marker and "Use " + marker[0] in window
            if "root delivery" in window or "checkpoint before compaction" in window:
                self.reply({"memories": [{"type": "semantic", "semantic_memory": f"Default color: {marker[0]}",
                                          "source": "correction", "confidence": 0.99}]})
            else:
                self.reply({"memories": []})
        elif self.path.endswith("/memories"):
            self.server.marker = re.search(r"blue-[0-9a-f]{10}", json.dumps(body))[0]
            self.reply({"status": "ok"})
        elif self.path.endswith("/retrieve"):
            self.reply({"variables": {"semantic_memory": f"Default color: {self.server.marker}"}})
        else:
            self.send_error(404)


class AcceptanceTests(unittest.TestCase):
    def connect(self, server):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_private_input(self):
        with tempfile.TemporaryDirectory() as path:
            file = Path(path) / "credentials"
            file.write_text(json.dumps(CALLER))
            file.chmod(0o644)
            with self.assertRaises(AcceptanceError):
                DRIVER["read_credentials"](path=file)
            file.chmod(0o400)
            self.assertEqual(DRIVER["read_credentials"](path=file), CALLER)
            link = file.with_suffix(".link")
            link.symlink_to(file)
            with self.assertRaises(OSError):
                DRIVER["read_credentials"](path=link)
            read, write = os.pipe()
            with os.fdopen(write, "wb") as stream:
                stream.write(json.dumps(CALLER).encode())
            self.assertEqual(DRIVER["read_credentials"](descriptor=read), CALLER)
            with self.assertRaises(OSError):
                os.fstat(read)

    def test_allowlists_and_secret_response(self):
        class Echo(Fixture):
            def do_POST(self):
                self.reply({"echo": CALLER["ordinary_token"]})

        upstream = self.connect(ThreadingHTTPServer(("127.0.0.1", 0), Echo))
        records = []
        relay = Relay("test-model", DRIVER["origin"](upstream, True), None, CALLER, LOCAL,
                      "graph", "blue-unique", 1, lambda event, **fields: records.append((event, fields)))
        target = self.connect(relay)
        headers = {"Authorization": "Bearer local-ordinary"}

        def status(path, body):
            try:
                with urlopen(Request(target + path, json.dumps(body).encode(), headers), timeout=5) as result:
                    return result.status, result.read()
            except HTTPError as error:
                return error.code, error.read()

        self.assertEqual(status("/v1/responses", {"model": "other"})[0], 400)
        self.assertEqual(status("/v1/responses", {"model": "test-model", "text": CALLER["tenant_key"]})[0], 400)
        self.assertEqual(status("/api/v1/graphs/another/retrieve", {"observation": "anything"})[0], 404)
        self.assertEqual(status("/v1/responses", {"model": "test-model"}), (502, b""))
        self.assertEqual(status("/v1/responses", {"model": "test-model"}), (429, b""))
        self.assertNotIn(CALLER["ordinary_token"], json.dumps(records))

    def test_live_origin_rules(self):
        parse = DRIVER["origin"]
        self.assertEqual(parse("https://acu.example", False).scheme, "https")
        self.assertEqual(parse("http://127.0.0.1:18762", False, plugmem=True).port, 18762)
        with self.assertRaises(AcceptanceError):
            parse("http://127.0.0.1:18762", False)
        for authority in ("localhost:18762", "127.0.0.2:18762", "127.1:18762", "[::1]:18762", "2130706433:18762",
                          "127.0.0.1.example:18762", "@127.0.0.1:18762", "127.0.0.1:0", "127.0.0.1:bad",
                          "127.0.0.1:18762/path", "127.0.0.1:18762?", "127.0.0.1:18762#", "127.0.\n0.1:18762"):
            with self.subTest(authority=authority), self.assertRaises(AcceptanceError):
                parse(f"http://{authority}", False, plugmem=True)

    def test_restart_requires_valid_confirmation(self):
        for frame, error in ((None, "Timed out"), (b"", "pipe closed"), (b"resume", "pipe closed"),
                             (b"continue\n", "Invalid"), (b"resume\nextra", "Invalid")):
            with self.subTest(frame=frame):
                read, write = os.pipe()
                events = []
                service = SimpleNamespace(record=lambda event, **_: events.append(event))
                with os.fdopen(read, "rb"), os.fdopen(write, "wb") as controller:
                    if frame is not None:
                        controller.write(frame)
                        controller.close()
                    with self.assertRaisesRegex(AcceptanceError, error):
                        DRIVER["wait_for_restart"](service, read, 0.05)
                self.assertEqual(events, ["restart_ready"])

    def test_restart_requires_healthy_service(self):
        class Unhealthy(Fixture):
            def do_GET(self):
                self.server.paths.append(self.path)
                if self.server.redirect:
                    self.send_response(302)
                    self.send_header("Location", "/elsewhere")
                    return self.end_headers()
                self.reply({**HEALTH, "chroma_available": False, "private": CALLER["tenant_key"]})

        server = ThreadingHTTPServer(("127.0.0.1", 0), Unhealthy)
        address = self.connect(server)
        for redirect in (True, False):
            with self.subTest(redirect=redirect):
                server.redirect, server.paths = redirect, []
                read, write = os.pipe()
                events = []
                service = SimpleNamespace(record=lambda event, **_: events.append(event), memory=DRIVER["origin"](address, False, plugmem=True))
                with os.fdopen(read, "rb"), os.fdopen(write, "wb") as controller:
                    controller.write(b"resume\n")
                    controller.flush()
                    with self.assertRaisesRegex(AcceptanceError, "PlugMem health check") as failure:
                        DRIVER["wait_for_restart"](service, read, 1)
                    self.assertNotIn(CALLER["tenant_key"], str(failure.exception))
                self.assertEqual(events, ["restart_ready"])
                self.assertEqual(server.paths, ["/api/v1/health"])

    def test_exact_recall_identifier(self):
        expected = "blue-0123456789"
        verify = DRIVER["verified_identifier"]
        self.assertEqual(verify(expected + "\n", expected), expected)
        for answer in ("", "blue-9876543210", expected + "0", expected + " blue-9876543210", f"Answer: {expected}"):
            with self.subTest(answer=answer), self.assertRaises(AcceptanceError):
                verify(answer, expected)

    def test_real_clients_with_mock_gateways(self):
        interfaces = {item["ifname"] for item in json.loads(subprocess.check_output(["ip", "-j", "link"]))}
        self.assertEqual(interfaces, {"lo"}, "Run the fixture in a loopback-only network namespace")
        for harness, model in (("claude-code", "claude-sonnet-4-6"), ("codex", "gpt-5.4")):
            with self.subTest(harness=harness):
                ordinary = ThreadingHTTPServer(("127.0.0.1", 0), Model)
                ordinary.model_calls, ordinary.requests = 0, []
                ordinary.kind = "claude" if harness == "claude-code" else "codex"
                ordinary.auto_compact = False
                memory = ThreadingHTTPServer(("127.0.0.1", 0), Memory)
                memory.created, memory.marker, memory.requests, memory.health_requests = False, "", [], 0
                read, write = os.pipe()
                restart_read, restart_write = os.pipe()
                with os.fdopen(write, "wb") as stream:
                    stream.write(json.dumps(CALLER).encode())
                args = [sys.executable, str(DIRECTORY / "run-coding-acceptance.py"), "--fixture", "--account", "fixture-account", "--harness", harness,
                        "--model", model, "--ordinary-origin", self.connect(ordinary), "--plugmem-origin", self.connect(memory),
                        "--max-model-posts", "14", "--credentials-fd", str(read), "--restart-fd", str(restart_read),
                        "--restart-timeout-seconds", "10"]
                evidence = []
                restarted = None
                with os.fdopen(read, "rb"), os.fdopen(restart_read, "rb"), os.fdopen(restart_write, "wb") as controller, \
                        subprocess.Popen(args, pass_fds=(read, restart_read), stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
                    timer = threading.Timer(140, process.kill)
                    timer.start()
                    try:
                        for line in process.stdout:
                            evidence.append(json.loads(line))
                            if evidence[-1]["event"] == "restart_ready":
                                self.assertIsNone(restarted)
                                self.assertTrue(memory.marker)
                                self.assertEqual(memory.health_requests, 0)
                                self.assertFalse(any(item.get("phase") == "recall" for item in evidence))
                                port = memory.server_port
                                memory.shutdown()
                                memory.server_close()
                                restarted = ThreadingHTTPServer(("127.0.0.1", port), Memory)
                                restarted.created, restarted.marker = memory.created, memory.marker
                                restarted.requests, restarted.health_requests = [], 0
                                self.connect(restarted)
                                controller.write(b"resume\n")
                                controller.flush()
                        stderr = process.stderr.read()
                        self.assertEqual(process.wait(), 0, stderr + json.dumps(evidence))
                    finally:
                        timer.cancel()
                        if process.poll() is None:
                            process.kill()
                self.assertIsNotNone(restarted)
                self.assertEqual(restarted.health_requests, 1)
                self.assertEqual(evidence[-1]["event"], "passed")
                events = [item["event"] for item in evidence]
                ready, healthy, recalled = (events.index(event) for event in ("restart_ready", "restart_health_verified", "fresh_session_recall"))
                first_recall = next(index for index, item in enumerate(evidence) if item.get("phase") == "recall")
                self.assertLess(ready, healthy)
                self.assertLess(healthy, first_recall)
                self.assertLess(first_recall, recalled)
                self.assertEqual(evidence[recalled]["identifier"], restarted.marker)
                self.assertTrue(any(item.get("correlation", {}).get("x-oneapi-request-id") for item in evidence))
                for secret in CALLER.values():
                    self.assertNotIn(secret, json.dumps(evidence) + stderr)
                self.assertEqual([path.rsplit("/", 1)[-1] for path, _, _ in restarted.requests], ["retrieve"])
                memory_ops = [key for _, key, _ in memory.requests + restarted.requests if key]
                self.assertEqual(len(set(memory_ops)), len(memory_ops))
                self.assertEqual(len(memory_ops), 3)
