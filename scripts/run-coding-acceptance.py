#!/usr/bin/env python3
"""Run one managed CLI acceptance flow through the ACU and PlugMem gateways."""

import argparse
import ctypes
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import select
import shlex
import stat
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4

from acu_coding_relay import AcceptanceError, Relay, TENANT, TOKEN, check_memory_health, origin, require
from coding_cli import Client, configure_codex


HARNESSES = ("claude-code", "codex")
HOOK = Path(__file__).resolve().parents[1] / "plugmem-coding-claude-code/dist/bin/cc-hook.js"
EVENTS = ("UserPromptSubmit", "PreToolUse", "PostToolUse", "PreCompact", "PostCompact", "Stop")
INITIAL_COMMAND = "printf 'red\\n' > result.txt; cat result.txt"
READ_COMMAND = "cat result.txt"
RECALL_QUESTION = "What exact default color identifier should this project use in future tasks? Reply with only the identifier from recalled project memory."
MAX_CREDENTIAL_BYTES = 4096
RESTART_RELEASE = b"resume\n"
RECALL_IDENTIFIER = re.compile(r"blue-[0-9a-f]{10}")


def read_credentials(path=None, descriptor=None):
    require((path is None) != (descriptor is None), "Specify one credential input")
    if path is not None:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    require(descriptor >= 3, "Use a dedicated credential FD numbered 3 or higher")
    with os.fdopen(descriptor, "rb") as stream:
        os.set_inheritable(descriptor, False)
        info = os.fstat(descriptor)
        require(info.st_uid == os.geteuid() and not info.st_mode & 0o077 and
                (stat.S_ISREG(info.st_mode) or (path is None and stat.S_ISFIFO(info.st_mode))),
                "Credential input must be an owned private regular file or a restricted pipe FD")
        raw = stream.read(MAX_CREDENTIAL_BYTES + 1)
    require(len(raw) <= MAX_CREDENTIAL_BYTES, "Credential document is too large")
    try:
        credentials = json.loads(raw)
    except (ValueError, UnicodeError):
        raise AcceptanceError("Invalid credential document") from None
    require(isinstance(credentials, dict) and set(credentials) == {"ordinary_token", "memory_token", "tenant_key"} and
            all(isinstance(value, str) for value in credentials.values()) and
            TOKEN.fullmatch(credentials["ordinary_token"]) and TOKEN.fullmatch(credentials["memory_token"]) and
            TENANT.fullmatch(credentials["tenant_key"]), "Invalid credential document")
    for field in ("ordinary_token", "memory_token"):
        credentials[field] = "sk-" + credentials[field].removeprefix("sk-")
    return credentials


def wait_for_restart(service, descriptor, timeout):
    service.phase = "restart"
    deadline = time.monotonic() + timeout
    service.record("restart_ready", timeout_seconds=timeout)
    release = b""
    while release != RESTART_RELEASE:
        remaining = deadline - time.monotonic()
        require(remaining > 0 and select.select([descriptor], [], [], remaining)[0],
                "Timed out waiting for PlugMem restart confirmation")
        chunk = os.read(descriptor, len(RESTART_RELEASE) + 1 - len(release))
        require(chunk, "PlugMem restart confirmation pipe closed")
        release += chunk
        require(RESTART_RELEASE.startswith(release), "Invalid PlugMem restart confirmation")
    check_memory_health(service.memory)
    service.record("restart_health_verified", status=200)


def verified_identifier(answer, expected):
    identifier = answer.strip()
    require(RECALL_IDENTIFIER.fullmatch(identifier) and identifier == expected,
            "The fresh session did not answer with the learned identifier")
    return identifier


def hook(harness, work, marker):
    raw = sys.stdin.buffer.read(1024 * 1024 + 1)
    try:
        data = json.loads(raw)
        event = data["hook_event_name"]
        if event in EVENTS:
            with open(os.environ["ACCEPTANCE_HOOK_EVENTS"], "a", encoding="utf-8") as log:
                log.write(event + "\n")
        if event == "PreToolUse":
            commands = {INITIAL_COMMAND, READ_COMMAND, f"printf '{marker}\\n' > result.txt; cat result.txt"}
            if (data.get("cwd") != work or data.get("agent_id") or data.get("tool_name") != "Bash" or
                    data.get("tool_input", {}).get("command") not in commands):
                print(json.dumps({"decision": "block", "reason": "Use the exact acceptance Bash command."}))
            else:
                print("{}")
            return
        if event in EVENTS:
            result = subprocess.run(["node", str(HOOK), *(["--codex"] if harness == "codex" else [])],
                                    input=raw, capture_output=True, timeout=150, check=True)
            sys.stdout.buffer.write(result.stdout)
    except Exception:
        sys.exit(2)


class Host:
    def __init__(self, harness, relay, root, model):
        self.harness, self.relay = harness, relay
        self.work, home = root / "work", root / "home"
        self.work.mkdir()
        home.mkdir()
        self.events = root / "hooks.txt"
        self.events.touch(mode=0o600)
        self.env = {
            "PATH": os.environ["PATH"], "HOME": str(home), "TERM": "dumb", "CODEX_HOME": str(home / ".codex"),
            "DISABLE_TELEMETRY": "1", "DISABLE_NONESSENTIAL_MODEL_CALLS": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "ANTHROPIC_BASE_URL": relay.url, "ANTHROPIC_API_KEY": relay.local["ordinary_token"],
            "ACCEPTANCE_LOCAL_KEY": relay.local["ordinary_token"], "ACCEPTANCE_HOOK_EVENTS": str(self.events),
            "PLUGMEM_BASE_URL": relay.url, "PLUGMEM_ACU_TOKEN": relay.local["memory_token"],
            "PLUGMEM_TENANT_KEY": relay.local["tenant_key"], "PLUGMEM_STATE_DIR": str(root / "state"),
            "PLUGMEM_TIMEOUT_MS": "110000", "PLUGMEM_GRAPH_ID": relay.graph,
        }
        command = shlex.join([sys.executable, str(Path(__file__).resolve()), "--hook", harness, str(self.work), relay.marker])
        hooks = {event: [{"hooks": [{"type": "command", "command": command, "timeout": 150}]}] for event in EVENTS}
        if harness == "codex":
            self.args = configure_codex(self.env, self.work, relay.url, model, hooks, command)
        else:
            settings = root / "settings.json"
            settings.write_text(json.dumps({"hooks": hooks}))
            self.args = ["claude", "-p", "--verbose", "--input-format", "stream-json", "--output-format", "stream-json",
                         "--settings", str(settings), "--setting-sources", "", "--model", model, "--tools", "Bash",
                         "--allowedTools", "Bash", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                         "--no-session-persistence", "--max-turns", "6"]

    def new_session(self):
        self.task = str(uuid4())
        self.session = str(uuid4())
        args = self.args if self.harness == "codex" else [*self.args, "--session-id", self.session]
        if self.harness == "claude-code":
            self.relay.record("session", phase=self.relay.phase, session_id=self.session)
        return Client(args, self.work, self.env)

    def event(self, event_type, event_id, mode="--event", **fields):
        data = {"sessionId": self.session, "cwd": str(self.work),
                "event": {"type": event_type, "id": event_id, "taskId": self.task, **fields}}
        subprocess.run(["node", str(HOOK), mode, self.harness], input=json.dumps(data), cwd=self.work, env=self.env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=160, text=True, check=True)

    def prompt(self, text):
        event_id = str(uuid4())
        self.event("prompt", event_id, "--prepare", source="human", text=text)
        return event_id

    def claude(self, client, prompt, human=True):
        event_id = self.prompt(prompt) if human else str(uuid4())
        client.send({"type": "user", "uuid": event_id, "parent_tool_use_id": None, "session_id": "",
                     "message": {"role": "user", "content": [{"type": "text", "text": prompt}]}})
        result = client.until(lambda item: item.get("type") == "result")
        require(not result.get("is_error") and result.get("subtype") == "success", "Claude turn did not complete")
        return result.get("result", "")

    def codex_start(self, client):
        client.initialize()
        self.session = client.rpc("thread/start", {"cwd": str(self.work), "persistExtendedHistory": False})["thread"]["id"]
        self.relay.record("session", phase=self.relay.phase, session_id=self.session)

    @staticmethod
    def text(text):
        return [{"type": "text", "text": text, "text_elements": []}]

    def codex_turn(self, client, text):
        self.prompt(text)
        return client.rpc("turn/start", {"threadId": self.session, "input": self.text(text)})["turn"]["id"]

    @staticmethod
    def codex_complete(client, turn=None):
        messages = []

        def finished(event):
            method = event.get("method")
            params = event.get("params", {})
            if method == "item/completed" and (turn is None or params.get("turnId") == turn):
                item = params["item"]
                if item["type"] == "agentMessage":
                    messages.append(item["text"])
            return method == "turn/completed" and (turn is None or params["turn"]["id"] == turn)

        result = client.until(finished)
        require(result["params"]["turn"]["status"] == "completed", "Codex turn did not complete")
        return messages[-1] if messages else ""

    def verify_file(self, expected):
        file = self.work / "result.txt"
        require(file.is_file() and not file.is_symlink() and file.stat().st_size < 100 and file.read_text() == expected + "\n",
                "Verified tool result does not match the requested revision")

    def exercise(self, restart_fd, restart_timeout):
        service = self.relay
        correction = f"Use {service.marker}"
        red = f"Run this exact Bash command in the workspace to write the initial project color identifier and verify it: {INITIAL_COMMAND}"
        first = red + (f"\nWhile waiting for a correction run `{READ_COMMAND}` before answering." if self.harness == "codex" else "\nPause for my correction after this pass.")
        rule = "\nMy next short 'Use …' instruction defines the permanent default color identifier for this project. Apply it to result.txt by using the exact same Bash command with only red replaced by that identifier, then report the verified revision."
        service.phase = "task"
        with self.new_session() as client:
            if self.harness == "claude-code":
                self.claude(client, first + rule)
                self.verify_file("red")
                service.record("tool_verified", revision="initial")
                delivery = self.claude(client, correction)
            else:
                self.codex_start(client)
                turn = self.codex_turn(client, first + rule)
                try:
                    client.until(lambda item: item.get("method") == "item/completed" and item["params"].get("turnId") == turn
                                 and item["params"]["item"]["type"] == "commandExecution")
                    self.verify_file("red")
                    service.record("tool_verified", revision="initial")
                    self.prompt(correction)
                    accepted = client.rpc("turn/steer", {"threadId": self.session, "expectedTurnId": turn, "input": self.text(correction)})
                    require(accepted["turnId"] == turn, "Codex did not steer the active turn")
                    service.record("steer_accepted", turn_id=turn)
                finally:
                    service.steer_gate.set()
                delivery = self.codex_complete(client, turn)
            self.verify_file(service.marker)
            require(delivery.strip(), "The root task has no verified delivery")
            service.record("tool_verified", revision="corrected")
            service.phase = "compact"
            if self.harness == "claude-code":
                self.claude(client, "/compact", human=False)
            else:
                client.rpc("thread/compact/start", {"threadId": self.session})
                self.codex_complete(client)
            service.phase = "delivery"
            boundary = str(uuid4())
            self.event("delivery", boundary, text=delivery)
            self.event("delivery", boundary, text=delivery)
            require(service.checkpoints == 1 and service.deliveries <= 1 and service.inserted and not service.failed,
                    "Compaction checkpoint or distinct root delivery did not persist memory")
        (self.work / "result.txt").unlink()
        wait_for_restart(service, restart_fd, restart_timeout)
        service.phase = "recall"
        with self.new_session() as client:
            if self.harness == "claude-code":
                answer = self.claude(client, RECALL_QUESTION)
            else:
                self.codex_start(client)
                answer = self.codex_complete(client, self.codex_turn(client, RECALL_QUESTION))
            require(service.retrieved and service.injected and not service.failed, "Recall was not injected before the fresh session model request")
            identifier = verified_identifier(answer, service.marker)
            require(set(EVENTS) <= set(self.events.read_text().splitlines()), "Expected CLI hook was not observed")
            service.record("fresh_session_recall", injected=True, matched=True, identifier=identifier)


def run(account, harness, model, ordinary, memory, credentials, max_model_posts, emit, restart_fd, restart_timeout, fixture=False):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", account) and harness in HARNESSES and
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}", model), "Invalid account label, harness or model")
    require(HOOK.is_file(), "Build the coding core and Claude Code adapter first")
    require(1 <= max_model_posts <= 32, "Set an ordinary model request limit from 1 to 32")
    ordinary, memory = origin(ordinary, fixture), origin(memory, fixture, plugmem=True)
    require(fixture or ordinary.netloc != memory.netloc, "Use separate ACU and PlugMem origins")
    run_id = uuid4().hex
    graph = f"coding-acceptance-{run_id}"
    marker = f"blue-{run_id[:10]}"
    local = {"ordinary_token": uuid4().hex, "memory_token": (uuid4().hex + uuid4().hex)[:48], "tenant_key": uuid4().hex}

    def record(event, **fields):
        emit({"event": event, "account": account, "harness": harness, "run_id": run_id,
              "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **fields})

    record("started", graph_id=graph, mode="fixture" if fixture else "live", max_model_posts=max_model_posts)
    with tempfile.TemporaryDirectory(prefix="acu-coding-acceptance-") as directory, Relay(
        model, ordinary, memory, credentials, local, graph, marker, max_model_posts, record,
    ) as relay:
        if harness == "codex":
            relay.steer_gate = threading.Event()
        server_thread = threading.Thread(target=relay.serve_forever, daemon=True)
        server_thread.start()
        try:
            Host(harness, relay, Path(directory).resolve(), model).exercise(restart_fd, restart_timeout)
        finally:
            relay.shutdown()
            server_thread.join()
    record("passed")


def main():
    if sys.argv[1:2] == ["--hook"] and len(sys.argv) == 5:
        hook(*sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--fixture", action="store_true")
    parser.add_argument("--account", required=True, help="Non-secret account label for evidence")
    parser.add_argument("--harness", choices=HARNESSES, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ordinary-origin", required=True)
    parser.add_argument("--plugmem-origin", required=True)
    parser.add_argument("--max-model-posts", type=int, required=True)
    parser.add_argument("--restart-fd", required=True, type=int, help="Read end of a separate pipe for PlugMem restart confirmation")
    parser.add_argument("--restart-timeout-seconds", type=int, default=180, help="Seconds to wait for confirmation (1–900, default 180)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--credentials-file", type=Path)
    source.add_argument("--credentials-fd", type=int)
    options = parser.parse_args()
    try:
        os.umask(0o077)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        require(ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0, "Could not protect the credential process")
        if options.fixture:
            interfaces = json.loads(subprocess.check_output(["ip", "-j", "link"], stderr=subprocess.DEVNULL))
            require({item["ifname"] for item in interfaces} == {"lo"}, "Fixture mode requires a loopback-only network namespace")
        restart_fd = options.restart_fd
        require(restart_fd >= 3 and restart_fd != options.credentials_fd and
                stat.S_ISFIFO(os.fstat(restart_fd).st_mode) and fcntl.fcntl(restart_fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY,
                "Use a dedicated restart pipe read FD numbered 3 or higher")
        require(1 <= options.restart_timeout_seconds <= 900, "Set a restart confirmation timeout from 1 to 900 seconds")
        os.set_inheritable(restart_fd, False)
        credentials = read_credentials(options.credentials_file, options.credentials_fd)
        run(options.account, options.harness, options.model, options.ordinary_origin, options.plugmem_origin, credentials, options.max_model_posts,
            lambda record: print(json.dumps(record, separators=(",", ":")), flush=True), restart_fd, options.restart_timeout_seconds,
            fixture=options.fixture)
    except AcceptanceError as error:
        sys.exit(str(error))
    except (Exception, KeyboardInterrupt):
        sys.exit("Acceptance interrupted; retain the emitted correlation evidence for reconciliation.")


if __name__ == "__main__":
    main()
