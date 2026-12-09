from __future__ import annotations

import asyncio
import json as json_module
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Barrier, Event
from uuid import UUID, uuid4

import pytest
import requests
from anyio import to_thread
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient

from plugmem.api import dependencies as deps
from plugmem.api.app import create_app
from plugmem.clients.acu import ACUInferenceError


TENANT_KEYS = {"one": "tenant-one-" * 4, "two": "tenant-two-" * 4}
CALLER_TOKENS = {"one": "sk-" + "One123" * 8, "two": "sk-" + "Two456" * 8}
EXTRACT = {"candidates": [{"kind": "correction", "window": "Use the corrected test fixture."}]}
SERVICE_KEY = "synthetic-private-service-key-fixture"
PRIVATE_BASE = "https://new-api.invalid/internal/services/acu-mem/v1"


def headers(tenant: str, operation_id=None) -> dict[str, str]:
    return {"X-API-Key": TENANT_KEYS[tenant], "Authorization": f"Bearer {CALLER_TOKENS[tenant]}",
            "Idempotency-Key": operation_id or str(uuid4())}


@pytest.fixture
def acu_app(monkeypatch, tmp_path):
    for name, value in {
        "PLUGMEM_INFERENCE_MODE": "acu",
        "ACU_NEW_API_BASE_URL": PRIVATE_BASE,
        "ACU_MEM_SERVICE_KEY": SERVICE_KEY,
        "PLUGMEM_ACU_STATE_PATH": str(tmp_path / "ledger.sqlite3"),
        "ACU_LLM_MODEL": "test-chat",
        "ACU_EMBEDDING_MODEL": "test-embedding",
        "PLUGMEM_ACU_TENANT_KEYS": json_module.dumps(TENANT_KEYS),
        "PLUGMEM_API_KEY": "legacy-service-key",
        "LLM_API_KEY": "legacy-llm-key",
        "OPENAI_API_KEY": "legacy-openai-key",
        "EMBEDDING_API_KEY": "legacy-embedding-key",
        "CHROMA_MODE": "ephemeral",
    }.items():
        monkeypatch.setenv(name, value)
    deps.reset_singletons()
    yield create_app()
    deps.reset_singletons()


@pytest.fixture
def relay(monkeypatch):
    calls = []

    def post(session, url, *, data, headers, allow_redirects, timeout):
        json = json_module.loads(data)
        assert not session.trust_env
        assert not allow_redirects
        assert session.adapters["https://"].max_retries.total == 0
        assert url.startswith(PRIVATE_BASE + "/")
        assert headers.keys() == {"Authorization", "X-ACU-Mem-Service-Key", "Idempotency-Key", "Content-Type"}
        assert headers["X-ACU-Mem-Service-Key"] == SERVICE_KEY
        assert UUID(headers["Idempotency-Key"]).version == 4
        assert headers["Authorization"] in {f"Bearer {token}" for token in CALLER_TOKENS.values()}
        assert "user" not in json and "source" not in json
        usage = {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3}
        if url.endswith("/embeddings"):
            assert json["model"] == "test-embedding"
            inputs = json["input"] if isinstance(json["input"], list) else [json["input"]]
            response = {"data": [{"index": index, "embedding": [1.0, 0.0]} for index in range(len(inputs))]}
        else:
            assert url.endswith("/chat/completions")
            assert json["model"] == "test-chat"
            usage.update(completion_tokens=2, total_tokens=5)
            response = {"choices": [{"message": {"content": "[]"}}]}
        calls.append((headers["Authorization"], url, usage.copy()))
        upstream = requests.Response()
        upstream.status_code = 200
        upstream._content = json_module.dumps({**response, "usage": usage}).encode()
        return upstream

    monkeypatch.setattr(requests.Session, "post", post)
    def unknown_receipt(*args, **kwargs):
        response = requests.Response()
        response.status_code = 404
        return response

    monkeypatch.setattr(requests.Session, "get", unknown_receipt)
    return calls


def test_two_callers_use_their_own_bearers_and_graphs(acu_app, relay):
    first = headers("one") | {"X-ACU-NewAPI-User-ID": "other", "X-ACU-Source": "forged"}
    second = headers("two")
    with TestClient(acu_app) as client:
        assert client.get("/api/v1/health").json()["status"] == "ok"
        assert not relay
        assert client.get("/api/v1/graphs", headers=first).json() == {"graphs": []}
        assert client.post("/api/v1/graphs", headers=first, json={"graph_id": "shared"}).status_code == 201
        assert client.get("/api/v1/graphs/shared", headers=second).status_code == 404
        assert client.post("/api/v1/graphs", headers=second, json={"graph_id": "shared"}).status_code == 201
        for caller, text in ((first, "first private memory"), (second, "second private memory")):
            memory = {"mode": "structured", "semantic": [{"semantic_memory": text, "tags": ["tag"]}]}
            assert client.post("/api/v1/graphs/shared/memories", headers=caller, json=memory).status_code == 200
            response = client.post("/api/v1/extract", headers=caller | {"Idempotency-Key": str(uuid4())}, json=EXTRACT)
            assert response.status_code == 200
            assert response.json() == {"memories": []}
            response = client.post("/api/v1/graphs/shared/reason", headers=caller | {"Idempotency-Key": str(uuid4())}, json={"observation": text})
            assert response.status_code == 200
            response = client.get("/api/v1/graphs/shared/nodes", headers=caller)
            assert text in response.text
            assert sum(phrase in response.text for phrase in ("first private memory", "second private memory")) == 1
            response = client.get("/api/v1/graphs/shared/recalls", headers=caller)
            assert text in response.text
            assert sum(phrase in response.text for phrase in ("first private memory", "second private memory")) == 1
        assert client.delete("/api/v1/graphs/shared", headers=second).status_code == 204
        assert client.get("/api/v1/graphs/shared", headers=first).status_code == 200
    for token in CALLER_TOKENS.values():
        usage = {url.rsplit("/", 1)[-1]: usage for bearer, url, usage in relay if bearer == f"Bearer {token}"}
        assert usage["embeddings"]["total_tokens"] == 3
        assert usage["completions"]["total_tokens"] == 5


def test_concurrent_requests_keep_their_tokens(acu_app, monkeypatch, relay):
    post = requests.Session.post
    barrier = Barrier(2)

    def wait_for_other_caller(session, url, **kwargs):
        barrier.wait(timeout=5)
        return post(session, url, **kwargs)

    monkeypatch.setattr(requests.Session, "post", wait_for_other_caller)
    with TestClient(acu_app) as client:
        first = client.post("/api/v1/graphs", headers=headers("one"), json={"graph_id": "concurrent"})
        second = client.post("/api/v1/graphs", headers=headers("two"), json={"graph_id": "concurrent"})
        assert first.status_code == second.status_code == 201

        def insert(tenant):
            return client.post("/api/v1/graphs/concurrent/memories", headers=headers(tenant), json={
                "mode": "structured", "semantic": [{"semantic_memory": tenant, "tags": []}],
            })

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert all(response.status_code == 200 for response in pool.map(insert, CALLER_TOKENS))
    assert {call[0] for call in relay} == {f"Bearer {token}" for token in CALLER_TOKENS.values()}


def test_missing_credentials_and_deferred_work_fail_closed(acu_app, relay):
    captured = []

    @acu_app.post("/api/v1/test-deferred")
    async def deferred(tasks: BackgroundTasks):
        def model_call():
            with pytest.raises(ACUInferenceError, match="active caller"):
                deps.get_llm().complete([])
            captured.append(True)

        copied_scope = copy_context()
        tasks.add_task(copied_scope.run, model_call)
        return {"queued": True}

    @acu_app.post("/api/v1/test-detached")
    async def detached():
        async def model_call():
            with pytest.raises(ACUInferenceError, match="active caller"):
                deps.get_embedder().embed("detached")
            with pytest.raises(ACUInferenceError, match="active caller"):
                await to_thread.run_sync(deps.get_embedder().embed, "detached worker")

        await asyncio.create_task(model_call())
        return {"blocked": True}

    with TestClient(acu_app) as client:
        assert client.post("/api/v1/extract", headers={"X-API-Key": TENANT_KEYS["one"]}, json=EXTRACT).status_code == 401
        assert client.post("/api/v1/extract", headers=headers("one") | {"X-API-Key": "legacy-service-key"}, json=EXTRACT).status_code == 401
        duplicated = list(headers("one").items()) + [("Authorization", f"Bearer {CALLER_TOKENS['two']}")]
        assert client.post("/api/v1/extract", headers=duplicated, json=EXTRACT).status_code == 401
        channel_override = headers("one") | {"Authorization": headers("one")["Authorization"] + "-1"}
        assert client.post("/api/v1/extract", headers=channel_override, json=EXTRACT).status_code == 401
        assert client.post("/api/v1/demo/seed", headers=headers("one")).status_code == 404
        assert client.post("/api/v1/test-detached", headers=headers("one")).status_code == 200
        assert client.post("/api/v1/test-deferred", headers=headers("one")).status_code == 200
        without_id = headers("one")
        del without_id["Idempotency-Key"]
        assert client.post("/api/v1/extract", headers=without_id, json=EXTRACT).status_code == 400
    assert captured == [True]
    with pytest.raises(ACUInferenceError, match="active caller"):
        deps.get_embedder().embed("deferred")
    assert not relay


@pytest.mark.parametrize("failure", ["timeout", "redirect", "bad_response", "credential_echo", "denied"])
def test_ambiguous_result_is_never_retried_or_echoed(acu_app, relay, monkeypatch, caplog, failure):
    attempts = []

    def post(session, url, *, headers, **kwargs):
        attempts.append(url)
        token = headers["Authorization"].split()[1]
        if failure == "timeout":
            raise requests.Timeout(token)
        response = requests.Response()
        response.status_code = {"redirect": 307, "bad_response": 200, "credential_echo": 200, "denied": 403}[failure]
        response.headers["Location"] = "https://another-host.invalid/"
        if failure == "credential_echo":
            response._content = json_module.dumps({"choices": [{"message": {"content": token}}]}).encode()
        else:
            response._content = token.encode()
        return response

    monkeypatch.setattr(requests.Session, "post", post)
    with TestClient(acu_app) as client:
        caller = headers("one")
        response = client.post("/api/v1/extract", headers=caller, json=EXTRACT)
        assert response.status_code == (403 if failure == "denied" else 502)
        assert CALLER_TOKENS["one"] not in response.text + caplog.text
        replay = client.post("/api/v1/extract", headers=caller, json=EXTRACT)
        assert replay.status_code == 409
        assert replay.json()["step_count"] == 1
        assert len(attempts) == 1


def test_concurrent_replay_reuses_receipt_and_never_dispatches(acu_app, relay, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    calls, lookups = [], []
    caller = headers("one")
    same_tenant_wrong_token = caller | {"Authorization": headers("two")["Authorization"]}
    status_url = f"/api/v1/acu/operations/{caller['Idempotency-Key']}/steps/1"

    def lost_response(session, url, *, headers, **kwargs):
        calls.append(headers["Idempotency-Key"])
        entered.set()
        assert release.wait(5)
        raise requests.ConnectionError("fixture discarded the charged response")

    def receipt(session, url, *, headers, **kwargs):
        assert headers == {"Authorization": caller["Authorization"], "X-ACU-Mem-Service-Key": SERVICE_KEY}
        lookups.append(url.rsplit("/", 1)[-1])
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"state":"completed","request_id":"acu-mem-fixture","result_available":false}'
        return response

    monkeypatch.setattr(requests.Session, "post", lost_response)
    monkeypatch.setattr(requests.Session, "get", receipt)
    with TestClient(acu_app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        original = pool.submit(client.post, "/api/v1/extract", headers=caller, json=EXTRACT)
        try:
            assert entered.wait(5)
            assert client.post("/api/v1/extract", headers=caller, json=EXTRACT).status_code == 409
            assert client.post("/api/v1/extract", headers=caller, json={"candidates": []}).status_code == 409
            assert client.post("/api/v1/extract", headers=same_tenant_wrong_token, json=EXTRACT).status_code == 409
            assert client.get(status_url, headers=same_tenant_wrong_token).status_code == 404
            assert client.get(status_url, headers=headers("two")).status_code == 404
        finally:
            release.set()
        response = original.result(timeout=5)
        assert response.status_code == 502
        assert response.json()["receipt"]["state"] == "completed"
        assert response.json()["receipt"]["result_available"] is False
        assert client.get(status_url, headers=caller).json() == response.json()["receipt"]
        assert client.post("/api/v1/extract", headers=caller, json=EXTRACT).json()["step_count"] == 1
    assert len(calls) == 1
    assert lookups == calls * 2
    ledger_bytes = (tmp_path / "ledger.sqlite3").read_bytes()
    assert all(secret.encode() not in ledger_bytes for secret in (*CALLER_TOKENS.values(), SERVICE_KEY, *TENANT_KEYS.values()))


@pytest.mark.parametrize("payload", [{}, {"choices": [{"message": {"content": None}}]},
                                     {"choices": [{"message": {"content": " \n"}}]}])
def test_unusable_chat_result_keeps_confirmed_receipt(acu_app, monkeypatch, payload):
    calls = []
    caller = headers("one")

    def post(session, url, *, headers, **kwargs):
        calls.append(headers["Idempotency-Key"])
        upstream = requests.Response()
        upstream.status_code = 200
        upstream._content = json_module.dumps(payload).encode()
        return upstream

    def receipt(session, url, *, headers, **kwargs):
        assert url.endswith("/model-calls/" + calls[0])
        assert headers["Authorization"] == caller["Authorization"]
        upstream = requests.Response()
        upstream.status_code = 200
        upstream._content = b'{"state":"completed","request_id":"acu-mem-fixture"}'
        return upstream

    monkeypatch.setattr(requests.Session, "post", post)
    monkeypatch.setattr(requests.Session, "get", receipt)
    with TestClient(acu_app) as client:
        response = client.post("/api/v1/extract", headers=caller, json=EXTRACT)
        assert response.status_code == 502
        assert response.json()["receipt"]["state"] == "completed"
        assert response.json()["receipt"]["result_available"] is False
        status_url = f"/api/v1/acu/operations/{caller['Idempotency-Key']}/steps/1"
        assert client.get(status_url, headers=caller).json() == response.json()["receipt"]
        replay = client.post("/api/v1/extract", headers=caller, json=EXTRACT)
        assert replay.status_code == 409
        assert replay.json()["step_count"] == 1
    assert len(calls) == 1
