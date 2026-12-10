from contextlib import closing
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
from urllib.parse import unquote, urlsplit
from uuid import UUID


MAX_BODY = 8 * 1024 * 1024
TOKEN = re.compile(r"(?:sk-)?[A-Za-z0-9]{48}")
TENANT = re.compile(r"[A-Za-z0-9_-]{32,256}")
REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,159}")
CORRELATION_HEADERS = ("x-request-id", "request-id", "x-oneapi-request-id", "x-new-api-request-id", "x-acu-request-id")


class AcceptanceError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise AcceptanceError(message)


def origin(value, fixture, *, plugmem=False):
    try:
        parsed = urlsplit(value)
        port = parsed.port
        loopback_http = re.fullmatch(r"http://127\.0\.0\.1(?::[0-9]+)?/?", value) is not None
        valid = (parsed.hostname and port != 0 and not re.search(r"[\s\x00-\x1f\x7f@?#]", value)
                 and parsed.path in ("", "/") and (loopback_http if fixture else
                                                     parsed.scheme == "https" or (plugmem and loopback_http)))
    except ValueError:
        valid = False
    require(valid, "Invalid service origin")
    return parsed


def check_memory_health(upstream):
    transport = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
    with closing(transport(upstream.hostname, upstream.port, timeout=5)) as connection:
        try:
            connection.request("GET", "/api/v1/health")
            response = connection.getresponse()
            require(response.status == 200, "PlugMem health check returned a non-200 status")
            body = response.read(4097)
            require(len(body) <= 4096, "PlugMem health check returned an oversized response")
            health = json.loads(body)
        except (OSError, http.client.HTTPException, ValueError, UnicodeError):
            raise AcceptanceError("PlugMem health check failed") from None
    require(isinstance(health, dict) and health.get("status") == "ok" and
            all(health.get(field) is True for field in ("llm_available", "embedding_available", "chroma_available")),
            "PlugMem health check reported an unhealthy dependency")


class Relay(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, model, ordinary, memory, credentials, local, graph, marker, max_model_posts, evidence):
        super().__init__(("127.0.0.1", 0), RelayHandler)
        self.model, self.ordinary, self.memory = model, ordinary, memory
        self.credentials, self.local = credentials, local
        self.secrets = tuple(value.removeprefix("sk-").encode() for value in credentials.values())
        self.graph, self.marker = graph, marker
        self.max_model_posts, self.model_posts = max_model_posts, 0
        self.operations = set()
        self.record = evidence
        self.lock = threading.Lock()
        self.phase = "startup"
        self.steer_gate = None
        self.inserted = False
        self.retrieved = False
        self.deliveries = 0
        self.checkpoints = 0
        self.injected = False
        self.failed = False

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}"

    def contains_secret(self, value):
        return any(secret in value for secret in self.secrets)

    def unsafe_json(self, value):
        if self.contains_secret(value):
            return True
        try:
            return self.contains_secret(json.dumps(json.loads(value), ensure_ascii=False).encode())
        except (ValueError, UnicodeError):
            return False

    def handle_error(self, *_args):
        with self.lock:
            self.failed = True
            self.record("transport_error")


class RelayHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        return self.relay()

    def do_POST(self):
        return self.relay()

    def deny(self, status=403):
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def relay(self):
        service = self.server
        path, _, query = self.path.partition("?")
        expected = f"/api/v1/graphs/{service.graph}"
        memory_routes = {("GET", expected): "graph", ("POST", "/api/v1/graphs"): "create_graph",
                         ("POST", "/api/v1/extract"): "extract", ("POST", expected + "/memories"): "insert",
                         ("POST", expected + "/retrieve"): "retrieve"}
        endpoint = memory_routes.get((self.command, unquote(path)))
        operation = None
        if endpoint:
            if query or self.headers.get("Authorization") != f"Bearer {service.local['memory_token']}" or self.headers.get("X-API-Key") != service.local["tenant_key"]:
                return self.deny()
            upstream = service.memory
            headers = {"Authorization": f"Bearer {service.credentials['memory_token']}", "X-API-Key": service.credentials["tenant_key"]}
            if endpoint in {"extract", "insert", "retrieve"}:
                operation = self.headers.get("Idempotency-Key", "")
                try:
                    if str(UUID(operation)) != operation or UUID(operation).version != 4:
                        return self.deny()
                except ValueError:
                    return self.deny()
                headers["Idempotency-Key"] = operation
        else:
            allowed = {"/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/v1/responses/compact"}
            if self.command != "POST" or path not in allowed or query not in {"", "beta=true"}:
                return self.deny(404)
            local_key = service.local["ordinary_token"]
            if self.headers.get("Authorization") != f"Bearer {local_key}" and self.headers.get("X-API-Key") != local_key:
                return self.deny()
            upstream = service.ordinary
            endpoint = path.rsplit("/", 1)[-1]
            bearer = service.credentials["ordinary_token"]
            headers = {"Authorization": f"Bearer {bearer}"}
            if path.startswith("/v1/messages"):
                headers["X-API-Key"] = bearer
            for name in ("anthropic-version", "anthropic-beta", "thread-id", "session-id", "x-claude-code-session-id", "user-agent", "originator"):
                value = self.headers.get(name, "")
                if value and len(value) < 1024 and not service.contains_secret(value.encode("latin1")):
                    headers[name] = value

        raw = None
        payload = {}
        if self.command == "POST":
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= MAX_BODY or self.headers.get("Transfer-Encoding"):
                    return self.deny(413)
                raw = self.rfile.read(length)
                payload = json.loads(raw)
                if not isinstance(payload, dict) or service.unsafe_json(raw):
                    return self.deny(400)
            except (ValueError, UnicodeError):
                return self.deny(400)
            headers["Content-Type"] = "application/json"
            if (endpoint == "create_graph" and payload != {"graph_id": service.graph}) or (upstream is service.ordinary and payload.get("model") != service.model):
                return self.deny(400)

        with service.lock:
            phase = service.phase
            fields = {"phase": phase, "route": endpoint}
            if operation:
                fields["operation_id"] = operation
                if operation not in service.operations and len(service.operations) >= 8:
                    service.failed = True
                    service.record("request_limit", **fields)
                    return self.deny(429)
                service.operations.add(operation)
            if upstream is service.ordinary:
                if service.model_posts >= service.max_model_posts:
                    service.failed = True
                    service.record("request_limit", **fields)
                    return self.deny(429)
                service.model_posts += 1
                fields["call"] = service.model_posts
                if phase == "recall" and raw and service.marker.encode() in raw and b"<plugmem-recall " in raw:
                    service.injected = True
            service.record("request", **fields)

        transport = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
        connection = transport(upstream.hostname, upstream.port, timeout=150)
        began_response = False
        try:
            if service.steer_gate and phase == "task" and endpoint == "responses" and fields["call"] == 2:
                service.steer_gate.wait(20)
            connection.request(self.command, self.path, body=raw, headers=headers)
            response = connection.getresponse()
            correlations = {name: value for name in CORRELATION_HEADERS if (value := response.getheader(name)) and
                            REQUEST_ID.fullmatch(value) and not service.contains_secret(value.encode())}
            with service.lock:
                service.record("response", status=response.status, correlation=correlations, **fields)
                if response.status >= 400 and not (endpoint == "graph" and response.status == 404):
                    service.failed = True
                if 200 <= response.status < 300:
                    if endpoint == "insert":
                        service.inserted = True
                    elif endpoint == "retrieve":
                        service.retrieved = True
                    elif endpoint == "extract":
                        service.deliveries += int(phase == "delivery")
                        service.checkpoints += int(phase == "compact")
            if response.status >= 300:
                return self.deny(response.status if response.status >= 400 else 502)
            stream = response.getheader("Content-Type", "").startswith("text/event-stream")
            if not stream:
                body = response.read(MAX_BODY + 1)
                if len(body) > MAX_BODY or service.unsafe_json(body):
                    raise AcceptanceError("Unsafe upstream response")
                self.send_response(response.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                began_response = True
                self.wfile.write(body)
                return
            self.send_response(response.status)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            began_response = True
            remaining = MAX_BODY
            while line := response.readline(min(remaining + 1, 256 * 1024)):
                remaining -= len(line)
                if remaining < 0 or not line.endswith(b"\n") or service.unsafe_json(line.removeprefix(b"data:").strip()):
                    raise AcceptanceError("Unsafe upstream stream")
                self.wfile.write(line)
                self.wfile.flush()
        except (AcceptanceError, OSError, http.client.HTTPException):
            with service.lock:
                service.failed = True
                service.record("transport_error", **fields)
            if not began_response:
                self.deny(502)
        finally:
            connection.close()
