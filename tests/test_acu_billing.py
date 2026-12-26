from __future__ import annotations

import asyncio
import base64
import json as json_module
import re
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import copy_context
from sqlite3 import connect
from threading import Barrier, Event
from uuid import UUID, uuid4

import pytest
import httpx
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
SMALL_PNG = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAwMCAO+/P1sAAAAASUVORK5CYII="
)


def promotion(session_id, *windows):
    return {"mode": "promotion", "session_id": session_id, "candidates": list(windows)}


def correction(window):
    return {"kind": "correction", "window": window}


def semantic(text, *tags):
    return {"type": "semantic", "semantic_memory": text, "tags": list(tags),
            "source": "correction", "confidence": 0.9}


def set_extraction(response, *memories):
    response._content = json_module.dumps({"choices": [{"message": {
        "content": json_module.dumps(memories),
    }}]}).encode()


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


def test_chat_waits_for_router_recovery_with_one_original_model_step(acu_app, relay, monkeypatch):
    original_post = requests.Session.post
    attempts = []

    def shared_router(session, url, **kwargs):
        assert url.endswith("/chat/completions")
        attempts.append(kwargs["headers"]["Idempotency-Key"])
        header_deadline = 45
        fallback_response_time = 35
        if kwargs["timeout"] <= header_deadline + fallback_response_time:
            raise requests.ReadTimeout()
        assert kwargs["timeout"] < 130
        return original_post(session, url, **kwargs)

    monkeypatch.setattr(requests.Session, "post", shared_router)
    caller = headers("one")
    with TestClient(acu_app) as client:
        response = client.post("/api/v1/extract", headers=caller, json=EXTRACT)
        assert response.status_code == 200
        duplicate = client.post("/api/v1/extract", headers=caller, json=EXTRACT)
        assert duplicate.json() == response.json()
    assert len(attempts) == len(relay) == 1


def test_router_promotion_and_recall_are_isolated_and_idempotent(acu_app, relay, monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO", logger="uvicorn.error.plugmem")
    router_key = "synthetic-router-lifecycle-key-fixture"
    accounts = tmp_path / "accounts.json"
    accounts.write_text('{"101":"one","102":"two"}')
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", router_key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    deps.get_config.cache_clear()
    original_post = requests.Session.post
    entered, release = Event(), Event()
    pause_provider = Event()

    def provider(session, url, **kwargs):
        if pause_provider.is_set():
            pause_provider.clear()
            entered.set()
            assert release.wait(5)
        response = original_post(session, url, **kwargs)
        if url.endswith("/chat/completions"):
            user_context = json_module.loads(kwargs["data"])["messages"][-1]["content"]
            if "Use pnpm for this fixture" in user_context:
                set_extraction(response, semantic("这个项目统一使用 pnpm", "package manager"))
        return response

    monkeypatch.setattr(requests.Session, "post", provider)
    base = "/api/v1/internal/router/users"
    lesson = promotion("fixture-session", correction("Use pnpm for this fixture"))
    query = {"observation": "这个项目应该统一用哪个工具安装依赖？", "min_confidence": 0.6}

    with TestClient(acu_app) as client:
        assert client.get("/api/v1/internal/router/health").status_code == 401
        assert client.get("/api/v1/internal/router/health", headers={"X-API-Key": router_key}).json()["status"] == "ok"
        assert client.post(f"{base}/101/memories", headers=headers("one"), json=lesson).status_code == 401
        first = headers("one") | {"X-API-Key": router_key}
        second = headers("two") | {"X-API-Key": router_key}
        assert client.post(f"{base}/103/memories", headers=first, json=lesson).status_code == 404
        assert client.post(f"{base}/101/retrieve", headers=first | {"Idempotency-Key": str(uuid4())}, json=query).json()["variables"] == {}
        receipt = f"{base}/101/operations/{first['Idempotency-Key']}"
        pause_provider.set()
        with ThreadPoolExecutor(max_workers=1) as pool:
            original = pool.submit(client.post, f"{base}/101/memories", headers=first, json=lesson)
            try:
                assert entered.wait(5)
                assert client.get(receipt, headers=first).json() == {"state": "reserved"}
                assert client.post(f"{base}/101/memories", headers=first, json=lesson).status_code == 409
                assert not relay
            finally:
                release.set()
            stored = original.result(timeout=20)
        assert stored.status_code == 200, stored.text
        steps = len(relay)
        assert steps and {call[0] for call in relay} == {first["Authorization"]}
        assert client.get(receipt, headers=headers("one")).status_code == 401
        assert client.get(receipt, headers=second).status_code == 404
        assert client.get(receipt.replace("/101/", "/102/"), headers=first).status_code == 404
        assert client.post(receipt, headers=first).status_code == 405
        assert client.get(f"{base}/101/operations/{uuid4()}", headers=first).status_code == 404
        checkpoint = client.get(receipt, headers=first)
        assert checkpoint.headers["cache-control"] == "no-store"
        assert checkpoint.json() == {"state": "completed"}
        assert client.post(f"{base}/101/memories", headers=first, json=lesson).json() == stored.json()
        assert client.post(f"{base}/101/memories", headers=second | {"Idempotency-Key": first["Idempotency-Key"]}, json=lesson).status_code == 409
        assert len(relay) == steps
        recalled = client.post(f"{base}/101/retrieve", headers=first | {"Idempotency-Key": str(uuid4())}, json=query)
        assert recalled.status_code == 200, recalled.text
        assert "统一使用 pnpm" in recalled.json()["variables"]["semantic_memory"]
        assert client.post(f"{base}/102/retrieve", headers=second, json=query).json()["variables"] == {}
        assert client.get("/api/v1/graphs/router", headers=headers("two")).status_code == 404
        assert all(call[0] == first["Authorization"] for call in relay)
    results = [record.getMessage() for record in caplog.records if record.name == "uvicorn.error.plugmem"]
    assert sum("semantic_written=1 procedural_written=0" in result for result in results) == 1
    assert sum("semantic_selected=1 procedural_selected=0" in result for result in results) == 1
    assert sum("semantic_selected=0 procedural_selected=0" in result for result in results) == 2
    assert any("outcome=written trigger=compact candidates=1 extracted=1 status=200" in result for result in results)
    assert any("outcome=hit injection_ready=1 status=200" in result for result in results)
    assert any("outcome=no_graph injection_ready=0 status=200" in result for result in results)
    assert all(re.search(r"elapsed_ms=\d+$", result) for result in results)
    for private in ("pnpm", query["observation"], lesson["session_id"], router_key, SERVICE_KEY, *CALLER_TOKENS.values()):
        assert all(private not in result for result in results)


@pytest.mark.parametrize("model_output", [
    "model echoed private transcript text",
    '[{"type":"unknown","text":"model echoed private transcript text"}]',
    '[{"type":"semantic","semantic_memory":"model echoed private transcript text",'
    '"tags":{},"confidence":0.9,"source":"correction"}]',
])
def test_invalid_router_promotion_is_unavailable_without_replay(
    acu_app, relay, monkeypatch, tmp_path, caplog, model_output,
):
    key = "synthetic-router-lifecycle-key-fixture"
    accounts = tmp_path / "accounts.json"
    accounts.write_text('{"101":"one"}')
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "rejected-promotion-chroma"))
    caplog.set_level("INFO")
    original_post = requests.Session.post

    def provider(session, url, **kwargs):
        response = original_post(session, url, **kwargs)
        response._content = json_module.dumps({"choices": [{"message": {"content": model_output}}]}).encode()
        return response

    monkeypatch.setattr(requests.Session, "post", provider)
    caller = headers("one") | {"X-API-Key": key}
    base = "/api/v1/internal/router/users/101"
    lesson = promotion("fixture-session", correction("Use a fixture-specific convention"))
    with TestClient(acu_app) as client:
        failed = client.post(f"{base}/memories", headers=caller, json=lesson)
        assert failed.status_code == 502
        assert failed.json() == {"detail": "Invalid Router promotion output"}
        receipt = client.get(f"{base}/operations/{caller['Idempotency-Key']}", headers=caller)
        assert receipt.json() == {"state": "reserved"}
        assert client.post(f"{base}/memories", headers=caller, json=lesson).status_code == 409
        assert client.get("/api/v1/graphs", headers=headers("one")).json() == {"graphs": []}
    assert len(relay) == 1
    assert "model echoed private transcript text" not in caplog.text
    assert caplog.text.count("outcome=invalid_output trigger=compact candidates=1 extracted=0 status=502") == 1
    assert "outcome=reserved trigger=compact status=409" in caplog.text


def test_local_embedding_pilot_namespaces_and_roles(acu_app, relay, monkeypatch, tmp_path):
    from plugmem.config import LOCAL_EMBEDDING_MODEL

    router_key = "synthetic-router-lifecycle-key-fixture"
    accounts = tmp_path / "accounts.json"
    accounts.write_text('{"101":"one","102":"two"}')
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", router_key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    deps.get_config.cache_clear()
    original_chat = requests.Session.post
    local_calls = []

    def legacy_provider(session, url, **kwargs):
        response = original_chat(session, url, **kwargs)
        if url.endswith("/chat/completions"):
            set_extraction(response, semantic("Use the canary package manager", "packages"))
        return response

    async def local_provider(client, url, *, content, headers):
        assert url == PRIVATE_BASE + "/embeddings"
        assert headers["Authorization"] == "Bearer " + CALLER_TOKENS["one"]
        assert UUID(headers["Idempotency-Key"]).version == 4
        payload = json_module.loads(content)
        assert payload["model"] == LOCAL_EMBEDDING_MODEL
        inputs = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
        local_calls.extend(inputs)
        return httpx.Response(200, json={"model": LOCAL_EMBEDDING_MODEL, "data": [
            {"index": index, "embedding": [1.0] + [0.0] * 383} for index, _ in enumerate(inputs)
        ]})

    monkeypatch.setattr(requests.Session, "post", legacy_provider)
    monkeypatch.setattr(httpx.AsyncClient, "post", local_provider)
    base = "/api/v1/internal/router/users"
    caller = headers("one") | {"X-API-Key": router_key}
    other = headers("two") | {"X-API-Key": router_key}
    lesson = promotion("canary-session", correction("Remember the canary package manager"))
    query = {"observation": "which package manager should I use?"}
    persistent = tmp_path / "isolated-chroma"
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    monkeypatch.setenv("CHROMA_PATH", str(persistent))
    with TestClient(acu_app) as client:
        old = client.post(f"{base}/101/memories", headers=caller, json=lesson)
        assert old.status_code == 200, old.text
        assert not local_calls

    monkeypatch.setenv("PLUGMEM_LOCAL_EMBEDDING_TENANTS", "one")
    deps.reset_singletons()
    with TestClient(acu_app) as client:
        assert client.post(f"{base}/101/memories", headers=caller, json=lesson).json() == old.json()
        assert not local_calls
        assert client.post(f"{base}/101/retrieve", headers=caller | {"Idempotency-Key": str(uuid4())}, json=query).json()["variables"] == {}
        new_caller = caller | {"Idempotency-Key": str(uuid4())}
        learned = client.post(f"{base}/101/memories", headers=new_caller, json=lesson)
        assert learned.status_code == 200, learned.text
        assert local_calls and all(text.startswith("passage: ") for text in local_calls)
        learning_calls = len(local_calls)
        assert client.post(f"{base}/101/memories", headers=new_caller, json=lesson).json() == learned.json()
        assert len(local_calls) == learning_calls
        recalled = client.post(f"{base}/101/retrieve", headers=caller | {"Idempotency-Key": str(uuid4())}, json=query)
        assert recalled.status_code == 200, recalled.text
        assert "canary package manager" in recalled.json()["variables"]["semantic_memory"]
        assert local_calls[learning_calls:] and all(text.startswith("query: ") for text in local_calls[learning_calls:])
        assert client.post(f"{base}/102/retrieve", headers=other, json=query).json()["variables"] == {}
        assert client.get("/api/v1/graphs/router", headers=headers("one")).status_code == 404

    monkeypatch.delenv("PLUGMEM_LOCAL_EMBEDDING_TENANTS")
    deps.reset_singletons()
    with TestClient(acu_app) as client:
        before_rollback = len(local_calls)
        recalled = client.post(f"{base}/101/retrieve", headers=caller | {"Idempotency-Key": str(uuid4())}, json=query)
        assert recalled.status_code == 200, recalled.text
        assert "canary package manager" in recalled.json()["variables"]["semantic_memory"]
        assert len(local_calls) == before_rollback


def test_router_enrollment_is_scoped_local_and_reversible(acu_app, relay, monkeypatch, tmp_path):
    from plugmem.config import LOCAL_EMBEDDING_MODEL

    accounts = tmp_path / "router-accounts.json"
    accounts.write_text('{"101":"one","102":"two"}')
    router_key = "synthetic-router-lifecycle-key-fixture"
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", router_key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    monkeypatch.setenv("PLUGMEM_LOCAL_EMBEDDING_TENANTS", "one")
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    deps.reset_singletons()
    chat = requests.Session.post
    roles = []

    def extract(session, url, **kwargs):
        assert url.endswith("/chat/completions")
        response = chat(session, url, **kwargs)
        set_extraction(response, semantic("Use the private package manager", "packages"))
        return response

    async def embed(client, url, *, content, headers):
        payload = json_module.loads(content)
        assert url == PRIVATE_BASE + "/embeddings" and payload["model"] == LOCAL_EMBEDDING_MODEL
        inputs = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
        roles.extend(text.split(":")[0] for text in inputs)
        return httpx.Response(200, json={"model": LOCAL_EMBEDDING_MODEL, "data": [
            {"index": index, "embedding": [1.0] + [0.0] * 383} for index, _ in enumerate(inputs)
        ]})

    monkeypatch.setattr(requests.Session, "post", extract)
    monkeypatch.setattr(httpx.AsyncClient, "post", embed)
    base = "/api/v1/internal/router/users"
    caller = headers("one") | {"X-API-Key": router_key}
    enrolled = caller | {"X-ACU-Mem-Enrollment": "local-e5-v1"}
    lesson = promotion("private-session", correction("Remember the private package manager"))
    query = {"observation": "Which package manager?"}
    receipt = f"{base}/103/operations/{caller['Idempotency-Key']}"
    with TestClient(acu_app) as client:
        for invalid in (caller, caller | {"X-ACU-Mem-Enrollment": "other"},
                        [*enrolled.items(), ("X-ACU-Mem-Enrollment", "local-e5-v1")]):
            assert client.post(f"{base}/103/memories", headers=invalid, json=lesson).status_code == 404
        assert client.get(receipt, headers=enrolled | {"X-API-Key": TENANT_KEYS["one"]}).status_code == 401
        assert client.post(f"{base}/102/memories", headers=enrolled, json=lesson).status_code == 404
        assert not relay and not roles
        learned = client.post(f"{base}/103/memories", headers=enrolled, json=lesson)
        assert learned.status_code == 200 and set(roles) == {"passage"}
        assert client.get(receipt, headers=enrolled).json() == {"state": "completed"}
        assert client.get(receipt, headers=caller).status_code == 404
        assert client.post(f"{base}/103/retrieve", headers=caller, json=query).status_code == 404
        assert client.post(f"{base}/104/retrieve", headers=enrolled, json=query).json()["variables"] == {}
        assert client.post(f"{base}/101/memories", headers=enrolled, json=lesson).status_code == 200
        assert ("one", True) in deps._acu_graph_managers
        assert len(deps.get_config().acu.tenant_keys) == len(TENANT_KEYS)
    deps.reset_singletons()
    with TestClient(acu_app) as client:
        roles.clear()
        assert client.post(f"{base}/103/memories", headers=enrolled, json=lesson).json() == learned.json()
        assert not roles
        recalled = client.post(f"{base}/103/retrieve", headers=enrolled | {"Idempotency-Key": str(uuid4())}, json=query)
        assert "private package manager" in recalled.json()["variables"]["semantic_memory"]
        assert set(roles) == {"query"}


@pytest.mark.parametrize("archive_failure", [None, "lookup", "retrieve", "merge"])
def test_standard_e5_recall_merges_archive_without_crossing_tenants(
    acu_app, relay, monkeypatch, tmp_path, archive_failure,
):
    import chromadb

    from plugmem.api.routes import retrieval
    from plugmem.config import LOCAL_EMBEDDING_MODEL
    from plugmem.storage.chroma import ChromaStorage

    router_key = "synthetic-router-lifecycle-key-fixture"
    accounts = tmp_path / "accounts.json"
    accounts.write_text('{"101":"one","102":"two"}')
    archive = tmp_path / "archive"
    live = tmp_path / "live"
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", router_key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    monkeypatch.setenv("PLUGMEM_LOCAL_EMBEDDING_TENANTS", "one,two")
    monkeypatch.setenv("PLUGMEM_E5_HISTORY_PATH", str(archive))
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    monkeypatch.setenv("CHROMA_PATH", str(live))
    embedding = [1.0] + [0.0] * 383
    for folder, prefix, generation in ((archive, "acu-", "old"), (live, "acu-e5u8-761b726d-", "new")):
        settings = chromadb.Settings(anonymized_telemetry=False) if folder == archive else None
        database = chromadb.PersistentClient(path=str(folder), settings=settings)
        for tenant in ("one", "two"):
            storage = ChromaStorage(database, collection_prefix=f"{prefix}{tenant}_")
            storage.create_graph("router")
            storage.add_semantic("router", semantic_id=0, text=f"{generation} record for {tenant}",
                                 confidence=0.9, embedding=embedding)
            storage.add_semantic("router", semantic_id=1, text=f"filtered {generation} record for {tenant}",
                                 confidence=0.3, embedding=embedding)
            storage.add_semantic("router", semantic_id=2, text=f"long {generation} record " + "x" * 1500,
                                 confidence=0.9, embedding=[0.8, 0.6] + [0.0] * 382)

    calls = []

    async def local_provider(client, url, *, content, headers):
        payload = json_module.loads(content)
        assert url == PRIVATE_BASE + "/embeddings"
        assert payload == {"model": LOCAL_EMBEDDING_MODEL, "input": "query: find the fixture"}
        calls.append(headers["Authorization"])
        return httpx.Response(200, json={"model": LOCAL_EMBEDDING_MODEL, "data": [
            {"index": 0, "embedding": embedding},
        ]})

    monkeypatch.setattr(httpx.AsyncClient, "post", local_provider)
    with TestClient(acu_app) as client:
        def fail_archive(*args, **kwargs):
            raise RuntimeError("private archive error detail")

        if archive_failure == "lookup":
            monkeypatch.setattr(retrieval, "get_e5_history_graph", fail_archive)
        elif archive_failure == "retrieve":
            for manager in deps._history_graph_managers.values():
                monkeypatch.setattr(manager.get_graph("router"), "retrieve_with_trace", fail_archive)
        elif archive_failure == "merge":
            original_merge = retrieval._combine_recall

            def fail_after_merge(*args):
                original_merge(*args)
                fail_archive()

            monkeypatch.setattr(retrieval, "_combine_recall", fail_after_merge)

        for user_id, tenant, other in ((101, "one", "two"), (102, "two", "one")):
            path = f"/api/v1/internal/router/users/{user_id}/retrieve"
            caller = headers(tenant) | {"X-API-Key": router_key}
            query = {"observation": "find the fixture", "min_confidence": 0.6, "session_id": "fixture"}
            recalled = client.post(path, headers=caller, json=query)
            assert recalled.status_code == 200
            body = recalled.json()
            semantic = body["variables"]["semantic_memory"]
            assert set(body) == {"mode", "variables", "reasoning_prompt"}
            assert f"new record for {tenant}" in semantic
            assert (f"old record for {tenant}" in semantic) == (archive_failure is None)
            assert (f"old record for {tenant}" in json_module.dumps(body["reasoning_prompt"])) == (
                archive_failure is None
            )
            receipt = f"/api/v1/internal/router/users/{user_id}/operations/{caller['Idempotency-Key']}"
            assert client.get(receipt, headers=caller).json() == {"state": "completed"}
            assert "filtered" not in semantic
            if archive_failure is None:
                assert len(semantic.strip()) <= 1000
            else:
                assert "x" * 1500 in semantic
            assert f"record for {other}" not in recalled.text
            assert client.post(path, headers=caller, json=query).json() == body
            assert client.post(path, headers=headers(tenant), json=query).status_code == 401
            assert client.post("/api/v1/graphs/router/retrieve", headers=headers(tenant), json=query).status_code == 404
    assert calls == ["Bearer " + CALLER_TOKENS[tenant] for tenant in ("one", "two")]
    assert not relay


@pytest.mark.parametrize("followup", ["success", "write_failure", "graph_change", "disconnect"])
def test_local_learning_retries_overload_before_graph_writes(acu_app, relay, monkeypatch, tmp_path, followup, caplog):
    from plugmem.clients.acu import current_acu_request
    from plugmem.config import LOCAL_EMBEDDING_MODEL

    caplog.set_level("INFO", logger="uvicorn.error.plugmem")
    router_key = "synthetic-router-lifecycle-key-fixture"
    accounts = tmp_path / "accounts.json"
    accounts.write_text('{"101":"one","102":"two"}')
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", router_key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    monkeypatch.setenv("PLUGMEM_LOCAL_EMBEDDING_TENANTS", "one")
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    deps.reset_singletons()

    original_post = requests.Session.post
    chat_keys, embedding_keys, settlements = [], [], []
    overloaded = Event()
    release = Event()

    def chat_provider(session, url, **kwargs):
        response = original_post(session, url, **kwargs)
        chat_keys.append(kwargs["headers"]["Idempotency-Key"])
        set_extraction(response, semantic("Use the canary package manager", "packages"))
        return response

    async def local_provider(client, url, *, content, headers):
        payload = json_module.loads(content)
        assert payload["model"] == LOCAL_EMBEDDING_MODEL
        inputs = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
        key = headers["Idempotency-Key"]
        assert key not in embedding_keys
        embedding_keys.append(key)
        if "passage: Use the canary package manager" in inputs and not overloaded.is_set():
            overloaded.set()
            assert await to_thread.run_sync(release.wait, 10)
            if followup == "disconnect":
                current_acu_request.get().disconnected.set()
            return httpx.Response(503)
        settlements.append((key, 0))
        return httpx.Response(200, json={"model": LOCAL_EMBEDDING_MODEL, "data": [
            {"index": index, "embedding": [1.0] + [0.0] * 383} for index, _ in enumerate(inputs)
        ]})

    monkeypatch.setattr(requests.Session, "post", chat_provider)
    monkeypatch.setattr(httpx.AsyncClient, "post", local_provider)
    path = "/api/v1/internal/router/users/101"
    caller = headers("one") | {"X-API-Key": router_key}
    receipt = path + "/operations/" + caller["Idempotency-Key"]
    protocol = "acu-mem-learning-retry-v1"
    lesson = promotion("incremental-canary", correction("Remember the canary package manager"))
    with TestClient(acu_app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        missing = client.get(receipt, headers=caller)
        assert (missing.status_code, missing.json()) == (404, {"state": "not_found", "protocol": protocol})
        pending = executor.submit(client.post, path + "/memories", headers=caller, json=lesson)
        try:
            assert overloaded.wait(15)
            assert client.get(receipt, headers=caller).json() == {"state": "reserved"}
            busy = client.post(path + "/memories", headers=caller | {"Idempotency-Key": str(uuid4())}, json=lesson)
            assert (busy.status_code, busy.json()["code"]) == (429, "acu_mem_learning_busy")
            empty_caller = caller | {"Idempotency-Key": str(uuid4())}
            empty = client.post(path + "/memories", headers=empty_caller, json=promotion("empty-canary"))
            assert empty.json() == {"status": "ok", "stats": {}}
            assert client.get(path + "/operations/" + empty_caller["Idempotency-Key"], headers=empty_caller).json() == {"state": "completed"}
            read = client.post(path + "/retrieve", headers=caller | {"Idempotency-Key": str(uuid4())},
                               json={"observation": "Canary package manager?"})
            assert read.status_code == 200, read.text
            assert "Use the canary package manager" not in read.json()["variables"]["semantic_memory"]
            graph = deps._acu_graph_managers[("one", True)].get_graph("router")
            assert not any(graph.storage.get_graph_stats("router").values())
        finally:
            release.set()
        assert pending.result(timeout=10).status_code == 503
        assert "outcome=gate_rejected trigger=compact status=429" in caplog.text
        failure = "disconnected" if followup == "disconnect" else "inference_failed"
        assert f"outcome={failure} trigger=compact candidates=1 extracted=1 status=503" in caplog.text
        assert "outcome=miss injection_ready=0 status=200" in caplog.text
        assert not any(graph.storage.get_graph_stats("router").values())
        if followup == "disconnect":
            assert client.get(receipt, headers=caller).json() == {"state": "reserved"}
            count = len(chat_keys), len(embedding_keys)
            assert client.post(path + "/memories", headers=caller, json=lesson).status_code == 409
            assert (len(chat_keys), len(embedding_keys)) == count
            return
        assert client.get(receipt, headers=caller).json() == {"state": "retryable", "protocol": protocol}
        wrong = client.get(receipt, headers=caller | {"Authorization": "Bearer " + CALLER_TOKENS["two"]})
        assert (wrong.status_code, wrong.json()) == (404, {"detail": "ACU operation unavailable"})
        prior_chat_keys = list(chat_keys)
        if followup == "write_failure":
            def fail_write(*args, **kwargs):
                assert current_acu_request.get().graph_write_started
                raise ACUInferenceError(503, "synthetic graph persistence failure")

            monkeypatch.setattr(graph, "insert", fail_write)
        if followup == "graph_change":
            monkeypatch.setitem(graph.tag2node, "packages", object())
        learned = client.post(path + "/memories", headers=caller, json=lesson)
        if followup in ("write_failure", "graph_change"):
            assert learned.status_code == (503 if followup == "write_failure" else 409), learned.text
            outcome = "write_failed" if followup == "write_failure" else "conflict"
            assert f"outcome={outcome} trigger=compact candidates=1 extracted=1" in caplog.text
            assert chat_keys == prior_chat_keys
            count = len(chat_keys), len(embedding_keys)
            assert client.get(receipt, headers=caller).json() == {"state": "reserved"}
            assert client.post(path + "/memories", headers=caller, json=lesson).status_code == 409
            assert (len(chat_keys), len(embedding_keys)) == count
            assert not any(graph.storage.get_graph_stats("router").values())
            return
        assert learned.status_code == 200, learned.text
        assert chat_keys == prior_chat_keys
        assert not graph.episodic_nodes
        assert len(graph.semantic_nodes) == 1
        assert client.get(receipt, headers=caller).json() == {"state": "completed"}
        settled = list(settlements)
        assert client.post(path + "/memories", headers=caller, json=lesson).json() == learned.json()
        assert settlements == settled and all(quota == 0 for _, quota in settled)
        assert len(embedding_keys) == len(settlements) + 1
        next_caller = caller | {"Idempotency-Key": str(uuid4())}
        rate_limited = client.post(path + "/memories", headers=next_caller, json=lesson)
        assert rate_limited.status_code == 429
        assert 0 < int(rate_limited.headers["Retry-After"]) <= 60
        next_receipt = client.get(path + "/operations/" + next_caller["Idempotency-Key"], headers=next_caller)
        assert (next_receipt.status_code, next_receipt.json()) == (404, {"state": "not_found", "protocol": protocol})


@pytest.mark.parametrize("candidates,steps", [([], 0), ([correction("Actually, stop for this fixture only")], 1)])
def test_router_empty_promotion_checkpoints_without_creating_a_graph(
    acu_app, relay, monkeypatch, tmp_path, candidates, steps, caplog,
):
    caplog.set_level("INFO", logger="uvicorn.error.plugmem")
    accounts = tmp_path / "accounts.json"
    accounts.write_text('{"101":"one"}')
    key = "synthetic-router-lifecycle-key-fixture"
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "empty-promotion-chroma"))
    deps.reset_singletons()
    caller = headers("one") | {"X-API-Key": key}
    body = promotion("empty-session", *candidates)
    path = "/api/v1/internal/router/users/101"
    with TestClient(acu_app) as client:
        assert client.post("/api/v1/graphs/router/promotion", headers=headers("one"), json=body).status_code == 404
        previous = {"mode": "trajectory", "goal": "old fixture", "steps": []}
        assert client.post(f"{path}/memories", headers=caller, json=previous).status_code == 422
        for _ in range(2):
            saved = client.post(f"{path}/memories", headers=caller, json=body)
            assert saved.json() == {"status": "ok", "stats": {}}
        assert client.post(f"{path}/memories", headers=caller, json=previous).status_code == 422
        assert client.get(f"{path}/operations/{caller['Idempotency-Key']}", headers=caller).json() == {"state": "completed"}
        assert client.get("/api/v1/graphs", headers=headers("one")).json() == {"graphs": []}
    assert len(relay) == steps and all(call[1].endswith("/chat/completions") for call in relay)
    outcome = "empty_decision" if candidates else "no_candidates"
    assert caplog.text.count(f"semantic_written=0 procedural_written=0 outcome={outcome}") == 1
    assert f"trigger=compact candidates={len(candidates)} extracted=0 status=200" in caplog.text
    assert caplog.text.count("outcome=duplicate trigger=compact status=200") == 1
    assert "stop for this fixture" not in caplog.text


def test_router_promotion_multimodal_payload_reaches_console_without_detail(
    acu_app, monkeypatch, tmp_path,
):
    router_key = "synthetic-router-lifecycle-key-fixture"
    accounts = tmp_path / "accounts.json"
    accounts.write_text('{"101":"one"}')
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", router_key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    deps.get_config.cache_clear()
    captured = []
    window = "User selected the attached reference."

    def provider(session, url, **kwargs):
        payload = json_module.loads(kwargs["data"])
        if url.endswith("/chat/completions"):
            captured.append(payload)
            response = {"choices": [{"message": {"content": "[]"}}], "usage": {
                "prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4,
            }}
        else:
            raise AssertionError(f"unexpected Console request: {url}")
        upstream = requests.Response()
        upstream.status_code = 200
        upstream._content = json_module.dumps(response).encode()
        return upstream

    monkeypatch.setattr(requests.Session, "post", provider)
    body = promotion("image-session", {
        "kind": "correction",
        "window": window,
        "content": [
            {"type": "text", "text": window},
            {"type": "image_url", "image_url": {"url": SMALL_PNG, "detail": "high"}},
            {"type": "text", "text": "Preserve the selected visual convention."},
        ],
    })
    path = "/api/v1/internal/router/users/101/memories"
    caller = headers("one") | {"X-API-Key": router_key}

    with TestClient(acu_app) as client:
        response = client.post(path, headers=caller, json=body)

    assert response.status_code == 200, response.text
    assert len(captured) == 1
    content = captured[0]["messages"][-1]["content"]
    assert content[0] == {"type": "text", "text": "CANDIDATES:"}
    assert window in content[1]["text"]
    assert sum(window in part.get("text", "") for part in content if part["type"] == "text") == 1
    assert content[2] == {"type": "image_url", "image_url": {"url": SMALL_PNG}}
    assert content[3] == {"type": "text", "text": "Preserve the selected visual convention."}
    assert "detail" not in json_module.dumps(content)

    encoded = SMALL_PNG.split(",", 1)[1]
    assert base64.b64decode(content[2]["image_url"]["url"].split(",", 1)[1]) == base64.b64decode(encoded)


def test_router_promotion_batches_structured_memories_on_the_target_graph(acu_app, relay, monkeypatch, tmp_path):
    accounts = tmp_path / "accounts.json"
    accounts.write_text('{"101":"one"}')
    key = "synthetic-router-lifecycle-key-fixture"
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "structured-promotion-chroma"))
    deps.reset_singletons()
    original_post = requests.Session.post
    inputs = []

    def provider(session, url, **kwargs):
        response = original_post(session, url, **kwargs)
        payload = json_module.loads(kwargs["data"])
        if url.endswith("/embeddings"):
            inputs.append(payload["input"])
        else:
            evidence = payload["messages"][-1]["content"]
            assert evidence.index("fixture failure") < evidence.index("fixture success")
            set_extraction(response, semantic("New fact", "existing tag", "new tag"), {
                "type": "procedural", "subgoal": "Verify lockfile", "procedural_memory": "Run the workspace lockfile check",
                "source": "failure_delta", "confidence": 0.8,
            })
        return response

    monkeypatch.setattr(requests.Session, "post", provider)
    tenant = headers("one")
    caller = headers("one") | {"X-API-Key": key}
    body = promotion("compact-session", correction("Actually, use the fixture policy"), {
        "kind": "failure_delta", "window": "Failure output: fixture failure\nSuccess output: fixture success",
    })
    path = "/api/v1/internal/router/users/101"
    with TestClient(acu_app) as client:
        assert client.post("/api/v1/graphs", headers=tenant, json={"graph_id": "router"}).status_code == 201
        seeded = client.post("/api/v1/graphs/router/memories", headers=tenant, json={
            "mode": "structured", "semantic": [{"semantic_memory": "Stored fact", "tags": ["existing tag"]}],
        })
        assert seeded.status_code == 200
        inputs.clear()
        saved = client.post(f"{path}/memories", headers=caller, json=body)
        assert saved.status_code == 200, saved.text
        stats = saved.json()["stats"]
        assert (stats["episodic"], stats["semantic"], stats["procedural"], stats["tag"]) == (0, 2, 1, 2)
        assert inputs == [["New fact", "new tag", "Verify lockfile", "Run the workspace lockfile check"]]
        assert client.post(f"{path}/memories", headers=caller, json=body).json() == saved.json()
        assert len(inputs) == 1
        assert client.post(f"{path}/memories", headers=caller, json=promotion("different")).status_code == 409


@pytest.mark.parametrize("distinct_subgoal", [False, True])
def test_router_recall_shares_query_vectors_with_procedures_and_audit(
    acu_app, relay, monkeypatch, tmp_path, distinct_subgoal,
):
    router_key = "synthetic-router-lifecycle-key-fixture"
    accounts = tmp_path / "accounts.json"
    accounts.write_text('{"101":"one"}')
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", router_key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    monkeypatch.setenv("CHROMA_MODE", "persistent")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "recall-chroma"))
    deps.get_config.cache_clear()
    original_post = requests.Session.post
    inputs = []

    def provider(session, url, **kwargs):
        response = original_post(session, url, **kwargs)
        if url.endswith("/embeddings"):
            payload = json_module.loads(kwargs["data"])["input"]
            inputs.append(payload)
            texts = payload if isinstance(payload, list) else [payload]
            body = response.json()
            for text, row in zip(texts, body["data"], strict=True):
                if text == "Use npm":
                    row["embedding"] = [0.8, 0.6]
            response._content = json_module.dumps(body).encode()
        return response

    monkeypatch.setattr(requests.Session, "post", provider)
    observation = "Which tool installs dependencies?"
    subgoal = "Verify the lockfile"
    query = {"observation": observation, "session_id": "recall-fixture"}
    if distinct_subgoal:
        query["subgoal"] = subgoal
    expected_input = [observation, subgoal] if distinct_subgoal else observation
    caller = headers("one") | {"X-API-Key": router_key}
    path = "/api/v1/internal/router/users/101/retrieve"
    with TestClient(acu_app) as client:
        assert client.post("/api/v1/graphs", headers=headers("one"), json={"graph_id": "router"}).status_code == 201
        seeded = client.post("/api/v1/graphs/router/memories", headers=headers("one"), json={
            "mode": "structured",
            "semantic": [
                {"semantic_memory": "Use npm", "confidence": 0.9},
                {"semantic_memory": "Use yarn", "confidence": 0.9},
            ],
            "procedural": [{"subgoal": subgoal, "procedural_memory": "Check yarn.lock", "confidence": 0.9}],
        })
        assert seeded.status_code == 200, seeded.text
        deps.reset_singletons()
        before = len(relay)
        inputs.clear()
        recalled = client.post(path, headers=caller, json=query)
        assert recalled.status_code == 200, recalled.text
        assert re.findall(r"Use (?:yarn|npm)", recalled.json()["variables"]["semantic_memory"]) == [
            "Use yarn", "Use npm",
        ]
        assert "Check yarn.lock" in recalled.json()["variables"]["procedural_memory"]
        assert inputs == [expected_input]
        assert len(relay) == before + 1
        assert relay[-1][0] == caller["Authorization"]
        assert client.post(path, headers=caller, json=query).json() == recalled.json()
        assert inputs == [expected_input]
        audit = client.get("/api/v1/graphs/router/recalls", headers=headers("one")).json()
        assert audit["count"] == 1
        assert audit["recalls"][0]["selected_semantic_ids"] == [1, 0]
        assert audit["recalls"][0]["selected_procedural_ids"] == [0]
        with closing(connect(tmp_path / "ledger.sqlite3")) as ledger:
            assert ledger.execute("SELECT endpoint FROM model_steps WHERE operation_id=?", (
                caller["Idempotency-Key"],
            )).fetchall() == [("embeddings",)]
        fresh = headers("one") | {"X-API-Key": router_key}
        assert client.post(path, headers=fresh, json=query).status_code == 200
        assert inputs == [expected_input, expected_input]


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


def test_learning_embedding_memo_checks_scope_and_does_not_cache_failure(acu_app, relay, monkeypatch):
    from plugmem.api import auth
    from plugmem.clients.acu import current_acu_request

    original_post = requests.Session.post
    calls = []

    def provider(session, url, **kwargs):
        inputs = json_module.loads(kwargs["data"])["input"]
        calls.append(inputs)
        if inputs == "retry" and calls.count("retry") == 1:
            raise requests.Timeout()
        return original_post(session, url, **kwargs)

    monkeypatch.setattr(requests.Session, "post", provider)
    monkeypatch.setattr(auth, "_inference_path", re.compile(r"/api/v1/test-learning-memo"))

    @acu_app.post("/api/v1/test-learning-memo")
    async def test_route():
        request = current_acu_request.get()
        request.operation_embeddings = {}
        with pytest.raises(ACUInferenceError, match="unavailable"):
            deps.get_embedder().embed("retry")
        first = deps.get_embedder().embed("retry")
        first[0] = 999
        assert deps.get_embedder().embed_batch(["retry", "batch miss", "batch miss"]) == [[1., 0.]] * 3
        assert deps.get_embedder().embed("batch miss") == [1., 0.]
        return {"ok": True}

    with TestClient(acu_app) as client:
        for tenant in ("one", "one", "two"):
            calls.clear()
            assert client.post("/api/v1/test-learning-memo", headers=headers(tenant), json={}).status_code == 200
            assert calls == ["retry", "retry", ["batch miss"]]


def test_local_query_deadline_starts_when_embedding_begins():
    import anyio

    from plugmem.clients.acu import ACUEmbeddingClient, ACURequest, current_acu_request
    from plugmem.config import LOCAL_EMBEDDING_MODEL

    class Relay:
        base_url = "https://new-api.invalid/internal/services/acu-mem/v1"

        def post(self, path, payload, timeout, decode):
            assert path == "embeddings"
            assert timeout == 2
            assert current_acu_request.get().embedding_deadline is not None
            return decode({
                "model": LOCAL_EMBEDDING_MODEL,
                "data": [{"index": 0, "embedding": [0.0] * 384}],
            })

    async def exercise():
        request = ACURequest(
            tenant="one", bearer=CALLER_TOKENS["one"], task_id=anyio.get_current_task().id,
            operation_id=str(uuid4()), embedding_role="query",
        )
        marker = current_acu_request.set(request)
        try:
            assert ACUEmbeddingClient(Relay(), LOCAL_EMBEDDING_MODEL, 2048).embed("query") == [0.0] * 384
        finally:
            current_acu_request.reset(marker)
        assert request.embedding_deadline is not None

    anyio.run(exercise)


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


@pytest.mark.parametrize("local", [False, True, "enrolled"])
def test_idle_preflights_exact_scope_and_reuses_scoped_checkpoint(acu_app, relay, monkeypatch, tmp_path, local, caplog):
    caplog.set_level("INFO", logger="uvicorn.error.plugmem")
    from plugmem.config import LOCAL_EMBEDDING_MODEL

    accounts = tmp_path / "router-accounts.json"
    accounts.write_text('{"101":"one","102":"two"}')
    router_key = "synthetic-private-router-key-fixture"
    monkeypatch.setenv("PLUGMEM_ROUTER_KEY", router_key)
    monkeypatch.setenv("PLUGMEM_ROUTER_ACCOUNTS_FILE", str(accounts))
    if local:
        monkeypatch.setenv("PLUGMEM_LOCAL_EMBEDDING_TENANTS", "one")
    if local == "enrolled":
        accounts.write_text('{"102":"one"}')
    deps.reset_singletons()
    operation = "00000000-0000-4000-8000-000000000001"
    grant = "ig1." + "fixture-grant-" * 4
    base = "/api/v1/internal/router/users/101"
    route = f"{base}/idle/memories"
    receipt = f"{base}/idle/operations/{operation}"
    raw = json_module.dumps(promotion("idle-fixture", correction("Actually, use the idle fixture"))).encode()
    scope = {"user_id": "101", "graph_id": "router", "operation_id": operation, "payload_sha256": sha256(raw).hexdigest()}
    auth = {"X-API-Key": router_key, "X-ACU-Mem-Idle-Grant": grant, "Idempotency-Key": operation,
            "Content-Type": "application/json"}
    if local == "enrolled":
        auth["X-ACU-Mem-Enrollment"] = "local-e5-v1"
    calls = []
    revoked = False

    def check_step(headers):
        assert headers["X-ACU-Mem-Idle-Grant"] == grant and "Authorization" not in headers
        assert headers["X-ACU-Mem-Operation-ID"] == operation
        assert headers["X-ACU-Mem-Step"] == str(len(calls) + 1)
        calls.append(headers["Idempotency-Key"])

    async def local_provider(client, url, *, content, headers):
        assert local and url == PRIVATE_BASE + "/embeddings"
        check_step(headers)
        payload = json_module.loads(content)
        assert payload["model"] == LOCAL_EMBEDDING_MODEL
        inputs = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
        assert all(text.startswith("passage: ") for text in inputs)
        return httpx.Response(200, json={"model": LOCAL_EMBEDDING_MODEL, "data": [
            {"index": index, "embedding": [1.0] + [0.0] * 383} for index, _ in enumerate(inputs)
        ]})

    def post(session, url, *, headers, allow_redirects, timeout, json=None, data=None):
        response = requests.Response()
        assert not session.trust_env and not allow_redirects
        assert headers["X-ACU-Mem-Service-Key"] == SERVICE_KEY
        if url.endswith("/idle-grants/validate"):
            assert "Authorization" not in headers
            assert "X-ACU-Mem-Step" not in headers
            response.status_code = 204 if not revoked and json == scope and headers["X-ACU-Mem-Idle-Grant"] == grant else 403
        elif url.endswith("/idle-grants"):
            assert headers["Authorization"] == f"Bearer {CALLER_TOKENS['one']}"
            assert json == scope | {"token_id": "201", "request_id": "fixture-original", "not_before": 21600}
            response.status_code = 200
            response._content = json_module.dumps({"grant": grant}).encode()
        else:
            check_step(headers)
            request = json_module.loads(data)
            if url.endswith("/embeddings"):
                assert not local
                inputs = request["input"] if isinstance(request["input"], list) else [request["input"]]
                result = {"data": [{"index": index, "embedding": [1.0, 0.0]} for index in range(len(inputs))]}
            else:
                assert url.endswith("/chat/completions")
                result = {"choices": [{"message": {"content": "[]"}}]}
            response.status_code = 200
            response._content = json_module.dumps(result).encode()
        return response

    monkeypatch.setattr(requests.Session, "post", post)
    monkeypatch.setattr(httpx.AsyncClient, "post", local_provider)
    with TestClient(acu_app) as client:
        original = {"X-API-Key": router_key, "Authorization": f"Bearer {CALLER_TOKENS['one']}"}
        mint = scope | {"token_id": "201", "request_id": "fixture-original", "not_before": 21600}
        if local == "enrolled":
            assert client.post(f"{base}/idle/grants", headers=original, json=mint).status_code == 404
            original["X-ACU-Mem-Enrollment"] = "local-e5-v1"
        assert client.post(f"{base}/idle/grants", headers=original, json=mint).json() == {"grant": grant}
        assert client.post(route, headers=auth | original, content=raw).status_code == 401
        assert client.post(route, headers=auth, content=raw + b" ").status_code == 403
        assert client.post(route.replace("/101/", "/102/"), headers=auth, content=raw).status_code == 403
        assert client.get(receipt, headers=auth).status_code == 404
        assert not calls
        accepted = client.post(route, headers=auth, content=raw)
        assert accepted.status_code == 200, accepted.text
        assert calls == ["8a71d52b-12f6-4673-9809-8cadb6def60d"]
        assert client.get(receipt, headers=auth).json() == {"state": "completed"}
        if local == "enrolled":
            disabled = {key: value for key, value in auth.items() if key != "X-ACU-Mem-Enrollment"}
            assert client.get(receipt, headers=disabled).status_code == 404
            assert client.post(route, headers=disabled, content=raw).status_code == 404
        assert client.get(receipt, headers=auth | {"X-ACU-Mem-Idle-Grant": grant + "wrong"}).status_code == 404
        assert client.get(receipt, headers=original).status_code == 401
        recorded = calls.copy()
        assert client.post(route, headers=auth, content=raw).json() == accepted.json()
        revoked = True
        assert client.post(route, headers=auth, content=raw).status_code == 403
        assert client.get(receipt, headers=auth).json() == {"state": "completed"}
        assert calls == recorded
    assert caplog.text.count("outcome=empty_decision trigger=idle candidates=1 extracted=0 status=200") == 1
    assert caplog.text.count("outcome=duplicate trigger=idle status=200") == 1
    assert "outcome=gate_rejected trigger=idle status=403" in caplog.text
    assert grant not in caplog.text and "idle-fixture" not in caplog.text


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
