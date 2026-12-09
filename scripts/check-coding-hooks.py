#!/usr/bin/env python3
import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


REQUEST = "Write the requested color to result.txt and verify the file."
CORRECTION = "Use blue"
FOLLOWUP = "What is the correct color convention for this project?"
RECALL = "fixture-recall: use blue"
HOOK = Path(__file__).resolve().parents[1] / "plugmem-coding-claude-code/dist/bin/cc-hook.js"
EVENTS = ("SessionStart", "UserPromptSubmit", "PostToolUse", "PreCompact", "PostCompact", "Stop")
FIXTURE_TOKEN = "a" * 48
FIXTURE_KEY = "t" * 32


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def reply(self, body, content_type="application/json"):
        data = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def auth(self):
        assert self.headers["X-API-Key"] == FIXTURE_KEY
        assert self.headers["Authorization"] == f"Bearer {FIXTURE_TOKEN}"

    def do_GET(self):
        if not self.path.startswith("/api/v1/graphs"):
            return self.send_error(404)
        self.auth()
        self.reply({"graph_id": "fixture", "stats": {"semantic": int(self.server.remembered)}})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        body = json.loads(raw)
        self.server.requests.append((self.path, body))
        if self.path.startswith("/api/v1/"):
            self.auth()
            operation = self.headers["Idempotency-Key"]
            assert uuid.UUID(operation).version == 4
            if self.path.endswith("/extract"):
                if self.server.crash_enabled:
                    self.server.crash_requests.put((operation, raw))
                    if not self.server.crash_received.is_set():
                        self.server.crash_received.set()
                        self.server.release_crashed_request.wait(20)
                        self.close_connection = True
                        return
                window = body["candidates"][0]["window"]
                memories = [{"type": "semantic", "semantic_memory": RECALL, "source": "correction", "confidence": 0.99}] if "root delivery" in window else []
                self.reply({"memories": memories})
            elif self.path.endswith("/memories"):
                self.server.remembered = True
                self.reply({"status": "ok"})
            elif self.path.endswith("/retrieve"):
                self.reply({"variables": {"semantic_memory": RECALL}})
            else:
                self.send_error(404)
        elif self.path.startswith("/v1/messages") and "count_tokens" in self.path:
            self.reply({"input_tokens": 100})
        elif self.path.startswith("/v1/messages"):
            self.messages(body)
        elif self.path.endswith("/responses/compact"):
            self.reply({"object": "response.compaction", "id": "cmp_1", "output": body["input"][-2:]})
        elif self.path.endswith("/responses"):
            self.openai_responses(body)
        else:
            self.send_error(404)

    def next_output(self, body):
        self.server.model_calls += 1
        call = self.server.model_calls
        if call == 1:
            return "tool", "printf 'red\\n' > result.txt; cat result.txt"
        if self.server.compacting:
            return "text", "Compaction summary: use blue."
        if self.server.followup:
            return "text", "The color convention is blue."
        if self.server.auto_compact_triggered:
            return "text", "Delivery: result.txt verified blue."
        if self.server.kind == "codex" and call == 2:
            assert self.server.steered.wait(15)
        serialized = json.dumps(body)
        if CORRECTION in serialized:
            if "fixture-blue-verified" not in serialized:
                return "tool", "printf 'blue\\n' > result.txt; cat result.txt; echo fixture-blue-verified"
            return "text", "Delivery: result.txt verified blue."
        if self.server.kind == "codex":
            return "tool", "cat result.txt"
        return "text", "First pass needs review."

    def stream(self, events, anthropic=False):
        self.reply("".join((f"event: {event['type']}\n" if anthropic else "") + f"data: {json.dumps(event)}\n\n" for event in events), "text/event-stream")

    def messages(self, body):
        kind, content = self.next_output(body)
        index = self.server.model_calls
        message = {"id": f"msg_{index}", "type": "message", "role": "assistant", "model": body["model"], "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 1}}
        block = {"type": "text", "text": ""} if kind == "text" else {"type": "tool_use", "name": "Bash", "id": f"toolu_{index}", "input": {}}
        delta = {"type": "text_delta", "text": content} if kind == "text" else {"type": "input_json_delta", "partial_json": json.dumps({"command": content, "description": "Update the fixture file"})}
        stop = "end_turn" if kind == "text" else "tool_use"
        if not body.get("stream"):
            message["content"] = [{**block, "text": content} if kind == "text" else {**block, "input": json.loads(delta["partial_json"])}]
            message["stop_reason"] = stop
            return self.reply(message)
        self.stream([{"type": "message_start", "message": message}, {"type": "content_block_start", "index": 0, "content_block": block}, {"type": "content_block_delta", "index": 0, "delta": delta}, {"type": "content_block_stop", "index": 0}, {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 16}}, {"type": "message_stop"}], anthropic=True)

    def openai_responses(self, body):
        kind, content = self.next_output(body)
        index = self.server.model_calls
        if kind == "tool":
            item = {"type": "function_call", "id": f"fc_{index}", "call_id": f"call_{index}", "name": "exec_command", "arguments": json.dumps({"cmd": content})}
        else:
            item = {"type": "message", "id": f"msg_{index}", "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": content, "annotations": []}]}
        if self.server.auto_compact and "echo fixture-blue-verified" in content:
            self.server.auto_compact_triggered = True
            input_tokens = 50_000
        else:
            input_tokens = 100
        response = {"id": f"resp_{index}", "object": "response", "status": "completed", "output": [item], "usage": {"input_tokens": input_tokens, "output_tokens": 16, "total_tokens": input_tokens + 16}}
        self.stream([{"type": "response.created", "response": {**response, "status": "in_progress", "output": []}}, {"type": "response.output_item.added", "output_index": 0, "item": item}, {"type": "response.output_item.done", "output_index": 0, "item": item}, {"type": "response.completed", "response": response}])


class Client:
    def __init__(self, args, work, env, root, log):
        self.messages = queue.Queue()
        self.request_id = 0
        with (root / f"{log}.stderr").open("w") as stderr:
            self.process = subprocess.Popen(args, cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True)

        def read_stream():
            with (root / f"{log}.jsonl").open("w") as stream_log:
                for line in self.process.stdout:
                    stream_log.write(line)
                    stream_log.flush()
                    try:
                        self.messages.put(json.loads(line))
                    except ValueError:
                        pass
            self.messages.put(None)

        threading.Thread(target=read_stream, daemon=True).start()

    def stop(self):
        self.process.terminate()
        self.process.wait(timeout=10)

    def send(self, message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def until(self, predicate):
        while message := self.messages.get(timeout=35):
            if predicate(message):
                return message
        raise RuntimeError("client closed before expected event")

    def rpc(self, method, params):
        self.request_id += 1
        self.send({"id": self.request_id, "method": method, "params": params})
        response = self.until(lambda item: item.get("id") == self.request_id)
        if "error" in response:
            raise RuntimeError(response)
        return response["result"]

    def initialize(self):
        self.rpc("initialize", {"clientInfo": {"name": "acu_fixture", "version": "1"}, "capabilities": {"experimentalApi": True}})
        self.send({"method": "initialized"})


def run_fixture(kind, root, server):
    work = root / "work"
    work.mkdir()
    home = root / "home"
    home.mkdir()
    log = root / "hooks.jsonl"
    probe = root / "probe.py"
    probe.write_text("import sys, json, pathlib, subprocess\nraw = sys.stdin.read()\np = json.loads(raw)\nwith open(sys.argv[1], 'a') as f: f.write(raw.replace('\\n', '') + '\\n')\nt = p.get('transcript_path')\nif t and pathlib.Path(t).exists():\n pathlib.Path(sys.argv[1] + '.' + p['hook_event_name'] + '.' + str(p.get('prompt', ''))[:8].replace('/', '_')).write_bytes(pathlib.Path(t).read_bytes())\nsubprocess.run(sys.argv[2:], input=raw, text=True, check=True)\n")
    command = shlex.join([sys.executable, str(probe), str(log), "node", str(HOOK), *(["--codex"] if kind == "codex" else [])])
    hooks = {event: [{"hooks": [{"type": "command", "command": command}]}] for event in EVENTS}
    address = f"http://127.0.0.1:{server.server_port}"
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "TERM": "dumb", "DISABLE_TELEMETRY": "1", "DISABLE_NONESSENTIAL_MODEL_CALLS": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "ANTHROPIC_BASE_URL": address, "ANTHROPIC_API_KEY": "fixture-anthropic", "CODEX_HOME": str(home / ".codex"), "FIXTURE_API_KEY": "fixture-openai", "PLUGMEM_BASE_URL": address, "PLUGMEM_ACU_TOKEN": FIXTURE_TOKEN, "PLUGMEM_TENANT_KEY": FIXTURE_KEY, "PLUGMEM_STATE_DIR": str(root / "state"), "PLUGMEM_DEBUG": "1"}
    harness = "claude-code" if kind == "claude" else "codex"
    session = str(uuid.uuid4())
    task = str(uuid.uuid4())

    def event(kind, event_id, mode="--event", **fields):
        payload = {"sessionId": session, "cwd": str(work), "event": {"type": kind, "id": event_id, "taskId": task, **fields}}
        return subprocess.check_output(["node", str(HOOK), mode, harness], input=json.dumps(payload), cwd=work, env=env, text=True)

    if kind == "claude":
        settings = root / "settings.json"
        settings.write_text(json.dumps({"hooks": hooks}))
        args = ["claude", "-p", "--verbose", "--input-format", "stream-json", "--output-format", "stream-json", "--session-id", session, "--settings", str(settings), "--setting-sources", "", "--model", "claude-sonnet-4-6", "--allowedTools", "Bash"]
    else:
        config = Path(env["CODEX_HOME"])
        config.mkdir()
        (config / "hooks.json").write_text(json.dumps({"hooks": hooks}))
        config_file = config / "config.toml"
        compact_config = 'model_auto_compact_token_limit = 32000\n' if server.auto_compact else ''
        config_file.write_text(f'''model = "gpt-5.4"
model_provider = "fixture"
approval_policy = "never"
sandbox_mode = "danger-full-access"
{compact_config}[features]
hooks = true
[model_providers.fixture]
name = "Fixture"
base_url = "{address}/v1"
env_key = "FIXTURE_API_KEY"
wire_api = "responses"
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
''')
        args = ["codex", "app-server"]
        lookup = Client(args, work, env, root, "discovery")
        try:
            lookup.initialize()
            declarations = lookup.rpc("hooks/list", {"cwds": [str(work)]})["data"][0]["hooks"]
            (root / "hooks-discovery.json").write_text(json.dumps(declarations, indent=2))
            with config_file.open("a") as config_output:
                assert len(declarations) == len(EVENTS)
                for declaration in declarations:
                    assert declaration["sourcePath"] == str(config / "hooks.json") and declaration["command"] == command
                    config_output.write(f'\n[hooks.state.{json.dumps(declaration["key"])}]\ntrusted_hash = {json.dumps(declaration["currentHash"])}\n')
        finally:
            lookup.stop()

    client = Client(args, work, env, root, "client")
    try:
        if kind == "claude":
            def submit(prompt, human=True):
                event_id = str(uuid.uuid4())
                if human:
                    event("prompt", event_id, "--prepare", source="human", text=prompt)
                client.send({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": prompt}]}, "uuid": event_id, "parent_tool_use_id": None, "session_id": ""})
                result = client.until(lambda item: item.get("type") == "result")
                assert not result.get("is_error"), result
                return result.get("result", "")

            submit(REQUEST)
            assert not server.remembered
            delivery = submit(CORRECTION)
            server.compacting = True
            submit("/compact", human=False)
            server.compacting = False
        else:
            client.initialize()
            session = client.rpc("thread/start", {"cwd": str(work), "persistExtendedHistory": True})["thread"]["id"]
            text = lambda prompt: [{"type": "text", "text": prompt, "text_elements": []}]
            def complete():
                last = ""

                def end(message):
                    nonlocal last
                    if message.get("method") == "item/completed":
                        item = message["params"]["item"]
                        if item["type"] == "agentMessage":
                            last = item["text"]
                    return message.get("method") == "turn/completed"

                return client.until(end)["params"]["turn"]["status"], last

            event("prompt", str(uuid.uuid4()), "--prepare", source="human", text=REQUEST)
            turn = client.rpc("turn/start", {"threadId": session, "input": text(REQUEST)})["turn"]["id"]
            client.until(lambda item: item.get("method") == "item/completed" and item["params"]["item"]["type"] == "commandExecution")
            event("prompt", str(uuid.uuid4()), "--prepare", source="human", text=CORRECTION)
            client.rpc("turn/steer", {"threadId": session, "expectedTurnId": turn, "input": text(CORRECTION)})
            server.steered.set()
            status, delivery = complete()
            assert status == "completed" and delivery == "Delivery: result.txt verified blue."
            if not server.auto_compact:
                server.compacting = True
                client.rpc("thread/compact/start", {"threadId": session})
                assert complete()[0] == "completed"
                server.compacting = False
        assert (work / "result.txt").read_text() == "blue\n"
        boundary = str(uuid.uuid4())
        event("delivery", boundary, text=delivery)
        event("delivery", boundary, text=delivery)
        task = str(uuid.uuid4())
        server.followup = True
        if kind == "claude":
            submit(FOLLOWUP)
        else:
            event("prompt", str(uuid.uuid4()), "--prepare", source="human", text=FOLLOWUP)
            client.rpc("turn/start", {"threadId": session, "input": text(FOLLOWUP)})
            assert complete()[0] == "completed"
    finally:
        client.stop()
        (root / "http.json").write_text(json.dumps(server.requests))

    scheduled = [json.loads(line) for line in log.read_text().splitlines()]
    assert set(EVENTS).issubset({item["hook_event_name"] for item in scheduled})
    if server.auto_compact:
        automatic = [item["hook_event_name"] for item in scheduled if item.get("trigger") == "auto" and item.get("turn_id") == turn]
        assert automatic == ["PreCompact", "PostCompact"], automatic
    windows = [body["candidates"][0]["window"] for path, body in server.requests if path.endswith("/api/v1/extract")]
    assert len(windows) == 2 and "checkpoint" in windows[0] and "root delivery" in windows[1], windows
    assert all(value in windows[0] for value in (REQUEST, CORRECTION, "red", "blue")), windows
    assert all(value in windows[1] for value in (REQUEST, CORRECTION, "Delivery:", "Prior context only")), windows
    assert len([path for path, _ in server.requests if path.endswith("/retrieve")]) == 1
    followup = [body for path, body in server.requests if ("/v1/messages" in path or path.endswith("/responses"))][-1]
    assert RECALL in json.dumps(followup), "recall was not injected into the real client's model request"
    print(kind, "fixture passed:", " → ".join(item["hook_event_name"] for item in scheduled))

    if kind == "codex":
        server.crash_enabled = True
        session, task = str(uuid.uuid4()), str(uuid.uuid4())
        event("prompt", "short", source="human", text="Use blue")
        payload = {"sessionId": session, "cwd": str(work), "event": {"type": "delivery", "id": "crash-root", "taskId": task, "text": delivery}}
        with subprocess.Popen(["node", str(HOOK), "--event", harness], stdin=subprocess.PIPE, env=env, cwd=work, text=True) as child:
            child.stdin.write(json.dumps(payload))
            child.stdin.close()
            try:
                first = server.crash_requests.get(timeout=10)
                assert server.crash_received.wait(5)
            finally:
                child.kill()
                child.wait(timeout=5)
                server.release_crashed_request.set()
        event("delivery", "crash-root", text=delivery)
        assert server.crash_requests.get(timeout=10) == first
        event("delivery", "crash-root", text=delivery)
        assert server.crash_requests.empty()
        print("SIGKILL recovery passed: exact request bytes and operation UUID reused")


def main():
    if {item["ifname"] for item in json.loads(subprocess.check_output(["ip", "-j", "link"]))} != {"lo"}:
        sys.exit("Run in a fresh network namespace with only loopback enabled")
    kind = sys.argv[1]
    auto_compact = sys.argv[2:] == ["--auto-compact"] and kind == "codex"
    if kind not in {"claude", "codex"} or (sys.argv[2:] and not auto_compact) or not HOOK.is_file():
        sys.exit("Build both TS packages and choose claude, codex, or codex --auto-compact")
    root = Path(tempfile.mkdtemp(prefix=f"acu-mem-{kind}-"))
    print(root, flush=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server:
        server.kind = kind
        server.auto_compact = auto_compact
        server.auto_compact_triggered = False
        server.requests = []
        server.remembered = False
        server.model_calls = 0
        server.steered = threading.Event()
        server.compacting = server.followup = False
        server.crash_enabled = False
        server.crash_received = threading.Event()
        server.crash_requests = queue.Queue()
        server.release_crashed_request = threading.Event()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        run_fixture(kind, root, server)


if __name__ == "__main__":
    main()
