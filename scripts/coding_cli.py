import json
from pathlib import Path
import queue
import subprocess
import threading
import time


class ClientError(Exception):
    def __init__(self, code=None):
        self.code = code if isinstance(code, int) else None


class Client:
    def __init__(self, args, work, env, root=None, log="client", timeout=180):
        self.messages = queue.Queue()
        self.request_id = 0
        self.timeout = timeout
        self.events = []
        stderr = (root / f"{log}.stderr").open("w") if root else None
        try:
            self.process = subprocess.Popen(args, cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=stderr or subprocess.DEVNULL, text=True)
        finally:
            if stderr:
                stderr.close()
        self.reader = threading.Thread(target=self.read_stream, args=(root, log), daemon=True)
        self.reader.start()

    def read_stream(self, root, log):
        stream_log = (root / f"{log}.jsonl").open("w") if root else None
        try:
            for line in self.process.stdout:
                if stream_log:
                    stream_log.write(line)
                    stream_log.flush()
                try:
                    self.messages.put(json.loads(line))
                except ValueError:
                    pass
        finally:
            if stream_log:
                stream_log.close()
            self.messages.put(None)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.stop()

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join(timeout=5)
        self.process.stdin.close()
        self.process.stdout.close()

    def send(self, message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def until(self, predicate):
        for index, message in enumerate(self.events):
            if predicate(message):
                return self.events.pop(index)
        deadline = time.monotonic() + self.timeout
        while message := self.messages.get(timeout=max(0.0, deadline - time.monotonic())):
            if predicate(message):
                return message
            if not self.reply_to_server_request(message):
                self.events.append(message)
            if time.monotonic() >= deadline:
                break
        raise ClientError()

    def reply_to_server_request(self, message):
        method = message.get("method", "")
        if "id" not in message or not method:
            return False
        if method.endswith("/requestApproval"):
            self.send({"id": message["id"], "result": {"decision": "decline"}})
        else:
            self.send({"id": message["id"], "error": {"code": -32601, "message": "Unsupported request"}})
        return True

    def rpc(self, method, params):
        self.request_id += 1
        response = self.until_response(method, params)
        if "error" in response:
            raise ClientError(response["error"].get("code"))
        return response["result"]

    def until_response(self, method, params):
        self.send({"id": self.request_id, "method": method, "params": params})
        return self.until(lambda item: item.get("id") == self.request_id and not item.get("method"))

    def initialize(self):
        self.rpc("initialize", {"clientInfo": {"name": "acu_mem_acceptance", "version": "1"}, "capabilities": {"experimentalApi": True}})
        self.send({"method": "initialized"})


def configure_codex(env, work, address, model, hooks, command, root=None, sandbox="workspace-write"):
    config = Path(env["CODEX_HOME"])
    config.mkdir()
    hooks_file = config / "hooks.json"
    hooks_file.write_text(json.dumps({"hooks": hooks}))
    config_file = config / "config.toml"
    config_file.write_text(f'''model = {json.dumps(model)}
model_provider = "acceptance"
approval_policy = "never"
sandbox_mode = {json.dumps(sandbox)}
web_search = "disabled"
[sandbox_workspace_write]
network_access = false
[analytics]
enabled = false
[features]
hooks = true
[model_providers.acceptance]
name = "ACU acceptance"
base_url = "{address}/v1"
env_key = "ACCEPTANCE_LOCAL_KEY"
wire_api = "responses"
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
''')
    args = ["codex", "app-server"]
    with Client(args, work, env, root, "discovery") as lookup:
        lookup.initialize()
        declarations = lookup.rpc("hooks/list", {"cwds": [str(work)]})["data"][0]["hooks"]
        if len(declarations) != len(hooks) or any(
            item["sourcePath"] != str(hooks_file) or item["command"] != command for item in declarations
        ):
            raise ClientError()
        if root:
            (root / "hooks-discovery.json").write_text(json.dumps(declarations, indent=2))
        with config_file.open("a") as output:
            for item in declarations:
                output.write(f'\n[hooks.state.{json.dumps(item["key"])}]\ntrusted_hash = {json.dumps(item["currentHash"])}\n')
    return args
