import os
from http.client import HTTPSConnection
from pathlib import Path
import re
import shutil
import socket
import ssl
import stat
import subprocess
import tempfile
import time
from contextlib import ExitStack
from uuid import uuid4

import pytest
import requests

from tests.test_acu_persistence import ROOT, run_plugmem, run_relay


PATCH = ROOT / "deploy/acu-api-direct-operation-receipt.patch"
NGINX = shutil.which("nginx")
PATHS = {"client_body": "body", "proxy": "proxy", "fastcgi": "fastcgi", "uwsgi": "uwsgi", "scgi": "scgi"}


def permissions(path):
    if not path.exists():
        return None
    info = path.stat()
    return info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)


@pytest.mark.skipif(not NGINX or not shutil.which("openssl") or not shutil.which("patch"),
                    reason="Requires local nginx, openssl and patch")
def test_receipt_through_https_nginx_and_reverse_patch(tmp_path):
    original = """    location = /api/v1/internal/router/health {
        proxy_pass http://127.0.0.1:18762;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-API-Key $http_x_api_key;
        proxy_set_header Connection "";
        proxy_connect_timeout 3s;
        proxy_read_timeout 10s;
        proxy_send_timeout 10s;
        proxy_next_upstream off;
        proxy_cache off;
        client_max_body_size 16m;
    }

    location ~ "^/api/v1/internal/router/users/[1-9][0-9]{0,17}/(retrieve|memories)$" {
        proxy_pass http://127.0.0.1:18762;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-API-Key $http_x_api_key;
        proxy_set_header Authorization $http_authorization;
        proxy_set_header Idempotency-Key $http_idempotency_key;
        proxy_set_header Content-Type $content_type;
        proxy_set_header Connection "";
        proxy_connect_timeout 3s;
        proxy_read_timeout 125s;
        proxy_send_timeout 10s;
        proxy_next_upstream off;
        proxy_cache off;
        client_max_body_size 16m;
    }

    location ~ ^/api/v1/internal/router/ {
        return 404;
    }
"""
    if source := os.environ.get("ACU_MEM_NGINX_BASELINE"):
        assert original in Path(source).read_text()

    flags = subprocess.run([NGINX, "-V"], check=True, text=True, capture_output=True).stderr
    host_paths = {Path(match) for match in re.findall(r"--http-\S+-temp-path=(/\S+)", flags)}
    host_paths.update(Path("/var/lib/nginx") / name for name in PATHS.values())
    baseline_permissions = {path: permissions(path) for path in host_paths}
    router_key, tenant_key, service_key = (uuid4().hex for _ in range(3))
    owner, other = (f"sk-{uuid4().hex}0123456789abcdef" for _ in range(2))
    operation = str(uuid4())
    root = "/api/v1/internal/router"
    receipt = f"{root}/users/101/operations/{operation}"
    auth = {"X-API-Key": router_key, "Authorization": f"Bearer {owner}"}
    calls = []
    promoted = [{"type": "semantic", "semantic_memory": "Use pnpm here", "tags": ["package-manager"],
                 "source": "correction", "confidence": 0.9}]

    with ExitStack() as stack:
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="plugmem-receipt-nginx-")))
        work.chmod(0o711)
        relay = stack.enter_context(run_relay({"owner": {"acuToken": owner}}, calls, service_key, promotion=promoted))
        listener = stack.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        upstream_port = listener.getsockname()[1]
        accounts = tmp_path / "accounts.json"
        accounts.write_text('{"101":"one","102":"two"}')
        stack.enter_context(run_plugmem(listener, f"http://127.0.0.1:{upstream_port}", {
            "PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT), "CHROMA_MODE": "ephemeral",
            "ANONYMIZED_TELEMETRY": "False", "PLUGMEM_INFERENCE_MODE": "acu",
            "PLUGMEM_ACU_STATE_PATH": str(tmp_path / "ledger.sqlite3"),
            "PLUGMEM_ACU_TENANT_KEYS": f'{{"one":"{tenant_key}","two":"{uuid4().hex}"}}',
            "PLUGMEM_ROUTER_KEY": router_key, "PLUGMEM_ROUTER_ACCOUNTS_FILE": str(accounts),
            "ACU_NEW_API_BASE_URL": relay, "ACU_MEM_SERVICE_KEY": service_key,
            "ACU_LLM_MODEL": "fixture-chat", "ACU_EMBEDDING_MODEL": "fixture-embedding",
        }, tmp_path))
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                        "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1",
                        "-keyout", str(work / "key.pem"), "-out", str(work / "cert.pem")],
                       check=True, capture_output=True)
        with socket.socket() as front:
            front.bind(("127.0.0.1", 0))
            port = front.getsockname()[1]
        config = work / "nginx.conf"
        vhost = work / "acu-api-direct.conf"
        vhost.write_text(original)
        user = "user www-data;" if os.geteuid() == 0 else ""
        temps = "\n".join(f"{kind}_temp_path {work}/{kind};" for kind in PATHS)
        config.write_text(f"""{user}
pid {work}/nginx.pid;
error_log {work}/error.log;
events {{ worker_connections 64; }}
http {{
    access_log off;
    {temps}
    server {{
        listen 127.0.0.1:{port} ssl;
        ssl_certificate {work}/cert.pem;
        ssl_certificate_key {work}/key.pem;
        include {work}/locations.conf;
    }}
}}
""")
        command = [NGINX, "-p", str(work), "-c", str(config)]

        def install():
            (work / "locations.conf").write_text(vhost.read_text().replace(":18762", f":{upstream_port}"))
            subprocess.run([*command, "-t"], check=True, capture_output=True)

        def patch(reverse=False, source=PATCH):
            subprocess.run(["patch", "--batch", "--fuzz=0", "--reverse" if reverse else "--forward",
                            str(vhost), str(source)], check=True, capture_output=True)

        install()
        process = subprocess.Popen([*command, "-g", "daemon off;"])

        def stop():
            try:
                process.terminate()
                process.wait(timeout=5)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
                assert {path: permissions(path) for path in host_paths} == baseline_permissions

        stack.callback(stop)
        session = stack.enter_context(requests.Session())
        session.trust_env = False
        session.verify = str(work / "cert.pem")

        def request(method, path, headers=auth, **options):
            return session.request(method, f"https://127.0.0.1:{port}{path}", headers=headers,
                                   timeout=5, allow_redirects=False, **options)

        def wait_for_status(status):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if request("GET", receipt).status_code == status:
                        return
                except (requests.ConnectionError, ssl.SSLError):
                    pass
                time.sleep(0.05)
            pytest.fail(f"isolated Nginx did not return HTTP {status}")

        def existing_routes():
            assert request("GET", f"{root}/health", {}).status_code == 401
            assert request("GET", f"{root}/health", {"X-API-Key": router_key}).status_code == 200
            query = {"observation": "Which package manager is used by this fixture?"}
            assert request("POST", f"{root}/users/101/retrieve", auth | {"Idempotency-Key": str(uuid4())},
                           json=query).status_code == 200
        def save_memory():
            memory = {"mode": "promotion", "session_id": "fixture", "candidates": [
                {"kind": "correction", "window": "Actually, use pnpm for the fixture project"},
            ]}
            return request("POST", f"{root}/users/101/memories", auth | {"Idempotency-Key": operation}, json=memory)

        wait_for_status(404)
        existing_routes()
        saved = save_memory()
        assert saved.status_code == 200
        assert saved.json()["stats"]["semantic"] == 1
        model_calls = len(calls)
        assert model_calls > 0
        patch()
        install()
        subprocess.run([*command, "-s", "reload"], check=True, capture_output=True)
        wait_for_status(200)
        for method in ("POST", "HEAD", "PUT", "DELETE", "OPTIONS"):
            assert request(method, receipt).status_code == 405
        for path in (receipt + "/", receipt + "?extra=1",
                     receipt.replace("/101/", "/0101/"), receipt.replace(operation, operation.upper()),
                     receipt.replace("/101/", "/102/"), receipt.replace(operation, str(uuid4()))):
            assert request("GET", path).status_code == 404
        raw = HTTPSConnection("127.0.0.1", port, timeout=5,
                              context=ssl.create_default_context(cafile=work / "cert.pem"))
        try:
            raw.request("GET", receipt.replace("operations", "oper%61tions"), headers=auth)
            assert raw.getresponse().status == 404
        finally:
            raw.close()
        for headers in ({}, {"X-API-Key": router_key}, auth | {"X-API-Key": tenant_key}):
            assert request("GET", receipt, headers).status_code == 401
        assert request("GET", receipt, auth | {"Authorization": f"Bearer {other}"}).status_code == 404
        checkpoint = request("GET", receipt)
        assert checkpoint.json() == {"state": "completed"}
        assert checkpoint.headers["Cache-Control"] == "no-store"
        assert save_memory().json() == saved.json()
        assert len(calls) == model_calls
        idle_patch = PATCH.with_name("acu-api-direct-idle-learning.patch")
        idle_base = f"{root}/users/101/idle"
        idle_receipt = f"{idle_base}/operations/{operation}"
        patch(source=idle_patch)
        install()
        subprocess.run([*command, "-s", "reload"], check=True, capture_output=True)
        deadline = time.monotonic() + 5
        while request("GET", idle_receipt, {}).status_code != 401 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert request("GET", idle_receipt, {}).status_code == 401
        assert request("GET", idle_receipt + "?extra=1", {}).status_code == 404
        assert request("POST", idle_receipt, {}).status_code == 405
        assert request("POST", f"{idle_base}/grants", {}, json={}).status_code == 401
        assert request("POST", f"{idle_base}/memories", {}, json={}).status_code == 401
        assert request("POST", f"{idle_base}/grant", {}, json={}).status_code == 404
        assert len(calls) == model_calls
        patch(reverse=True, source=idle_patch)
        existing_routes()
        model_calls = len(calls)

        patch(reverse=True)
        assert vhost.read_text() == original
        install()
        subprocess.run([*command, "-s", "reload"], check=True, capture_output=True)
        wait_for_status(404)
        assert save_memory().json() == saved.json()
        assert len(calls) == model_calls
        existing_routes()
