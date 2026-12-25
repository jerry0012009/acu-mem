from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
import requests


ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "plugmem-coding-core/dist/index.js"
QUESTION = "这个项目应该用什么包管理器？"
FACTS = {"first": "测试项目统一用 pnpm 安装依赖", "second": "测试项目统一用 yarn 安装依赖"}

CLIENT_DRIVER = """
import { readFileSync } from 'node:fs';
import { PlugMemClient, resolveConfig } from './plugmem-coding-core/dist/index.js';

const { baseUrl, callers, facts, question, stage } = JSON.parse(readFileSync(0, 'utf8'));
const client = new PlugMemClient(resolveConfig({ baseUrl }));
const graphId = 'package-manager';
const query = { observation: question };
for (const [name, caller] of Object.entries(callers)) {
  const operation = (number) => ({ ...caller, operationId: `00000000-0000-4000-8000-${String(number).padStart(12, '0')}` });
  const memory = { mode: 'structured', semantic: [{ semantic_memory: facts[name], tags: ['package-manager'] }],
    procedural: [{ subgoal: question, procedural_memory: `Check the repository lockfile. ${facts[name]}` }] };
  if (stage === 'write') {
    const { graphs } = await client.listGraphs(caller);
    if (graphs.length !== 0) throw new Error('Expected an empty tenant before insertion');
    await client.ensureGraph(graphId, caller);
    await client.insertMemories(graphId, memory, operation(1));
  } else {
    await client.insertMemories(graphId, memory, operation(1));
    const { variables } = await client.retrieve(graphId, query, operation(2));
    const reasonQuery = { ...query, mode: 'semantic_memory' };
    const { reasoning } = await client.reason(graphId, reasonQuery, operation(3));
    await client.reason(graphId, reasonQuery, operation(3));
    console.log(JSON.stringify({ name, memory: variables.semantic_memory.trim(), procedural: variables.procedural_memory.trim(), reasoning }));
  }
}
"""


@contextmanager
def run_relay(callers, calls, service_key, *, facts=FACTS, chat_model="fixture-chat",
              embedding_model="fixture-embedding", on_receipt=None, promotion=None):
    token_owners = {f"Bearer {caller['acuToken']}": name for name, caller in callers.items()}
    call_keys = {}

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send_json(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            key = self.path.removeprefix("/internal/services/acu-mem/v1/model-calls/")
            owner = token_owners.get(self.headers.get("Authorization"))
            stored_owner, kind = call_keys.get(key, (None, None))
            if not on_receipt or owner is None or owner != stored_owner or self.headers.get("X-ACU-Mem-Service-Key") != service_key:
                self.send_error(404)
                return
            self.send_json(on_receipt(owner, key, kind))

        def do_POST(self):
            owner = token_owners.get(self.headers.get("Authorization"))
            if owner is None or self.headers.get("X-API-Key") is not None or self.headers.get("X-ACU-Mem-Service-Key") != service_key:
                self.send_error(401)
                return
            key = self.headers.get("Idempotency-Key")
            if not key or key in call_keys:
                self.send_error(409)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/internal/services/acu-mem/v1/embeddings" and payload["model"] == embedding_model:
                inputs = payload["input"]
                texts = inputs if isinstance(inputs, list) else [inputs]
                if any(fact in texts for name, fact in facts.items() if name != owner):
                    self.send_error(403)
                    return
                response = {
                    "data": [{"index": index, "embedding": [1.0, 0.0]} for index in range(len(texts))],
                }
                kind = "embedding"
            elif self.path == "/internal/services/acu-mem/v1/chat/completions" and payload["model"] == chat_model:
                prompt = "\n".join(message["content"] for message in payload["messages"])
                recovered = [fact for fact in facts.values() if fact in prompt]
                if recovered and recovered != [facts[owner]]:
                    self.send_error(403)
                    return
                if promotion is not None:
                    content, kind = json.dumps(promotion), "promotion"
                else:
                    content = (
                        recovered[0] if recovered
                        else '**Tags:** ["package-manager"]\n### Next Subgoal\nChoose a package manager'
                    )
                    kind = "reason" if recovered else "plan"
                response = {"choices": [{"message": {"content": content}}]}
            else:
                self.send_error(404)
                return
            response["usage"] = {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3}
            call_keys[key] = (owner, kind)
            calls.append((owner, kind))
            self.send_json(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as relay:
        worker = Thread(target=relay.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{relay.server_port}/internal/services/acu-mem/v1"
        finally:
            relay.shutdown()
            worker.join()


@contextmanager
def run_plugmem(listener, base_url, env, tmp_path):
    with (tmp_path / "uvicorn.log").open("w+") as log, subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "plugmem.api.app:app", "--fd", str(listener.fileno())],
        cwd=tmp_path, env=env, pass_fds=(listener.fileno(),), stdout=log, stderr=log,
    ) as process:
        try:
            with requests.Session() as session:
                session.trust_env = False
                deadline = time.monotonic() + 60
                while process.poll() is None and time.monotonic() < deadline:
                    try:
                        result = session.get(f"{base_url}/api/v1/health", timeout=2)
                        if result.ok and result.json()["status"] == "ok":
                            break
                    except requests.RequestException:
                        time.sleep(0.1)
                else:
                    log.seek(0)
                    pytest.fail(f"Local PlugMem failed to start:\n{log.read()}")
            yield process.pid
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


@pytest.mark.skipif(shutil.which("node") is None or not CLIENT.exists(), reason="Build the TypeScript client first")
def test_acu_persistent_chroma_recall_after_restart(tmp_path):
    callers = {
        name: {"tenantKey": secrets.token_urlsafe(32), "acuToken": "sk-" + secrets.token_hex(24)}
        for name in FACTS
    }
    child_env = {"PATH": os.environ["PATH"]}
    calls = []
    service_key = secrets.token_urlsafe(32)

    with run_relay(callers, calls, service_key) as relay_url, socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server_env = child_env | {
            "PYTHONPATH": str(ROOT),
            "CHROMA_MODE": "persistent",
            "CHROMA_PATH": str(tmp_path / "chroma"),
            "ANONYMIZED_TELEMETRY": "False",
            "PLUGMEM_INFERENCE_MODE": "acu",
            "PLUGMEM_ACU_TENANT_KEYS": json.dumps({name: caller["tenantKey"] for name, caller in callers.items()}),
            "ACU_NEW_API_BASE_URL": relay_url,
            "ACU_MEM_SERVICE_KEY": service_key,
            "PLUGMEM_ACU_STATE_PATH": str(tmp_path / "ledger.sqlite3"),
            "ACU_LLM_MODEL": "fixture-chat",
            "ACU_EMBEDDING_MODEL": "fixture-embedding",
        }

        def drive(stage):
            result = subprocess.run(
                ["node", "--input-type=module", "-e", CLIENT_DRIVER],
                cwd=ROOT, env=child_env, text=True, capture_output=True, timeout=30,
                input=json.dumps({"stage": stage, "baseUrl": base_url, "callers": callers, "facts": FACTS, "question": QUESTION}),
            )
            assert result.returncode == 0, result.stderr
            return [json.loads(line) for line in result.stdout.splitlines()]

        with run_plugmem(listener, base_url, server_env, tmp_path) as first_pid:
            drive("write")
        write_calls = Counter(calls)
        assert (tmp_path / "chroma/chroma.sqlite3").is_file()

        with run_plugmem(listener, base_url, server_env, tmp_path) as second_pid:
            results = drive("read")
        assert first_pid != second_pid

    read_calls = Counter(calls) - write_calls
    for result in results:
        name = result["name"]
        assert result["memory"] == f"Fact 0 (Sem Node 0): {FACTS[name]}"
        assert result["procedural"] == f"Experience 0 (Proc Node 0): Check the repository lockfile. {FACTS[name]}"
        assert result["reasoning"] == FACTS[name]
        assert write_calls[name, "embedding"] > 0
        # Retrieve and reason each embed the query once. Replayed operations use their checkpoint.
        assert read_calls[name, "embedding"] == 2
        assert read_calls[name, "plan"] == 1
        assert read_calls[name, "reason"] == 1
        summary = {kind: read_calls[name, kind] for kind in ("embedding", "plan", "reason")}
        print(f"{name} recovered {result['memory']} (relay calls {summary})")
    assert [result["name"] for result in results] == list(FACTS)
