"""Request-scoped access to New API's private acu-mem ingress."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial, wraps
import json
import math
import re
from time import monotonic
from typing import Callable, ParamSpec, TypeVar

import httpx
import requests
from anyio import Event, create_task_group, fail_after, get_current_task, to_thread
from anyio.from_thread import check_cancelled, run

from plugmem.clients.acu_state import ACULedger, matches_secret
from plugmem.clients.embedding import EmbeddingClient
from plugmem.clients.llm import LLMClient
from plugmem.config import ACUConfig, LOCAL_EMBEDDING_MODEL


ACU_CHAT_READ_TIMEOUT_SECONDS = 120
IDLE_GRANT = re.compile(r"ig1\.[A-Za-z0-9_.-]{16,2030}")
_OPERATION_EMBEDDING_LIMIT = 256
LOCAL_QUERY_EMBEDDING_DEADLINE_SECONDS = 3.5


class ACUInferenceError(RuntimeError):
    def __init__(self, status: int, detail: str, **recovery):
        super().__init__(detail)
        self.status = status
        self.recovery = recovery


@dataclass
class RouterStats:
    started: float = field(default_factory=monotonic)
    status: int = 500
    outcome: str | None = None
    candidates: int = 0
    extracted: int = 0
    semantic_written: int = 0
    procedural_written: int = 0
    semantic_selected: int = 0
    procedural_selected: int = 0
    history_semantic_selected: int = 0
    history_procedural_selected: int = 0
    injection_ready: bool = False


@dataclass
class ACURequest:
    tenant: str
    bearer: str | None = field(repr=False)
    task_id: int = field(default_factory=lambda: get_current_task().id)
    operation_id: str | None = None
    ledger: ACULedger | None = None
    step: int = 0
    router_lifecycle: bool = False
    stats: RouterStats = field(default_factory=RouterStats, init=False)
    embedding_role: str | None = None
    embedding_deadline: float | None = None
    graph_write_started: bool = False
    retryable_step: int | None = None
    disconnected: Event = field(default_factory=Event, repr=False)
    idle_grant: str | None = field(default=None, repr=False)
    operation_embeddings: dict[tuple[str, str, str | None, str], tuple[float, ...]] | None = field(
        default=None, init=False, repr=False,
    )

    def revoke(self) -> None:
        self.bearer = None
        self.idle_grant = None
        if self.operation_embeddings is not None:
            self.operation_embeddings.clear()
            self.operation_embeddings = None

    @property
    def credential(self) -> str | None:
        return self.idle_grant or self.bearer


current_acu_request: ContextVar[ACURequest | None] = ContextVar("current_acu_request", default=None)
_acu_worker: ContextVar[ACURequest | None] = ContextVar("acu_request_worker", default=None)
_Parameters = ParamSpec("_Parameters")
_Result = TypeVar("_Result")


def require_acu_request(*, for_inference: bool = False) -> ACURequest:
    request = current_acu_request.get()
    if request is None or request.credential is None:
        raise ACUInferenceError(401, "An active caller ACU credential is required")
    try:
        task_id = get_current_task().id
    except RuntimeError:
        if for_inference and _acu_worker.get() is not request:
            raise ACUInferenceError(401, "An active caller ACU credential is required") from None
        check_cancelled()
    else:
        if task_id != request.task_id:
            raise ACUInferenceError(401, "An active caller ACU credential is required")
    return request


def acu_request_worker(handler: Callable[_Parameters, _Result]):
    @wraps(handler)
    async def run(*args: _Parameters.args, **kwargs: _Parameters.kwargs) -> _Result:
        invoke = partial(handler, *args, **kwargs)
        if current_acu_request.get() is None:
            return await to_thread.run_sync(invoke)
        request = require_acu_request()

        def run_in_request():
            marker = _acu_worker.set(request)
            try:
                return invoke()
            finally:
                _acu_worker.reset(marker)

        return await to_thread.run_sync(run_in_request)

    return run


class ACURelay:
    def __init__(self, config: ACUConfig):
        self._config = config

    @property
    def base_url(self) -> str:
        return self._config.base_url

    def _headers(self, bearer: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {bearer}",
            "X-ACU-Mem-Service-Key": self._config.service_key,
        }

    def _idle_headers(self, grant: str, operation: str, step: int) -> dict[str, str]:
        return {
            "X-ACU-Mem-Service-Key": self._config.service_key,
            "X-ACU-Mem-Idle-Grant": grant,
            "X-ACU-Mem-Operation-ID": operation,
            "X-ACU-Mem-Step": str(step),
        }

    def _grant_request(self, path: str, headers: dict, payload: dict):
        try:
            with requests.Session() as session:
                session.trust_env = False
                return session.post(f"{self.base_url}/{path}", headers=headers, json=payload,
                                    allow_redirects=False, timeout=4)
        except requests.RequestException:
            raise ACUInferenceError(503, "Idle authorization is unavailable") from None

    def mint_idle(self, bearer: str, payload: dict) -> str:
        response = self._grant_request("idle-grants", self._headers(bearer), payload)
        if response.status_code == 200:
            try:
                grant = response.json()["grant"]
                if isinstance(grant, str) and IDLE_GRANT.fullmatch(grant):
                    return grant
            except (ValueError, TypeError, KeyError):
                pass
        raise ACUInferenceError(403, "Idle authorization denied")

    def validate_idle(self, grant: str, payload: dict) -> None:
        response = self._grant_request("idle-grants/validate", {
            "X-ACU-Mem-Service-Key": self._config.service_key, "X-ACU-Mem-Idle-Grant": grant,
        }, payload)
        if response.status_code != 204:
            raise ACUInferenceError(403, "Idle authorization denied")

    def receipt(self, credential: str, call_key: str, operation: str | None = None, step: int = 0) -> dict:
        headers = self._idle_headers(credential, operation, step) if operation else self._headers(credential)
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(
                    f"{self._config.base_url}/model-calls/{call_key}", headers=headers,
                    allow_redirects=False, timeout=5,
                )
                if response.status_code == 200:
                    data = response.json()
                    if isinstance(data, dict):
                        request_id = data.get("request_id")
                        state = data.get("state")
                        if (
                            isinstance(request_id, str)
                            and re.fullmatch(r"acu-mem-[A-Za-z0-9_-]{1,100}", request_id)
                            and not matches_secret(request_id.encode("ascii"), credential, self._config.service_key)
                            and state in ("unknown", "pending", "completed")
                        ):
                            return {"state": state, "request_id": request_id, "result_available": False}
        except (requests.RequestException, ValueError):
            pass
        return {"state": "unknown", "result_available": False}

    def post(self, path: str, payload: dict, timeout: int, decode: Callable[[dict], _Result]) -> _Result:
        request = require_acu_request(for_inference=True)
        credential = request.credential
        if credential is None or request.operation_id is None or request.ledger is None:
            raise ACUInferenceError(409, "An active ACU operation reservation is required")
        wire_payload = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if matches_secret(wire_payload, credential, self._config.service_key):
            raise ACUInferenceError(400, "Credentials belong in authentication headers")
        request.step += 1
        scope = (request.tenant, request.operation_id)
        idle = request.idle_grant is not None
        if idle and request.step > 32:
            raise ACUInferenceError(429, "Idle operation step limit reached")
        local_learning = request.embedding_role == "passage"
        pilot_learning = local_learning and not idle
        if local_learning:
            if request.disconnected.is_set():
                raise ACUInferenceError(502, "Local learning caller disconnected")
            if request.graph_write_started:
                raise ACUInferenceError(502, "Local learning cannot start inference after graph writes")
            if request.step > 256:
                raise ACUInferenceError(413, "Local learning exceeded its model step limit")
        if pilot_learning:
            call_key, cached, physical_step = request.ledger.reserve_pilot_step(scope, request.step, path, wire_payload)
            if cached is not None:
                return json.loads(cached)
            if call_key is None:
                raise ACUInferenceError(409, "ACU model step cannot safely resume")
        else:
            call_key = request.ledger.reserve_step(scope, request.step, path, wire_payload, idle=idle)
            physical_step = request.step
        auth = self._idle_headers(credential, request.operation_id, physical_step) if idle else self._headers(credential)
        headers = {**auth, "Content-Type": "application/json", "Idempotency-Key": call_key}
        url = f"{self._config.base_url}/{path}"
        if path == "embeddings" and payload["model"] == LOCAL_EMBEDDING_MODEL:
            remaining = timeout if request.embedding_deadline is None else min(timeout, request.embedding_deadline - monotonic())
            try:
                decoded = decode(run(self._local_embedding, request, url, headers, wire_payload, remaining))
            except (httpx.HTTPError, TimeoutError, ValueError, KeyError, IndexError, TypeError):
                raise ACUInferenceError(502, "Local embedding result unavailable", step=physical_step) from None
            except ACUInferenceError as error:
                if pilot_learning and error.status in (429, 503, 504):
                    request.retryable_step = request.step
                raise ACUInferenceError(error.status, "Local embedding result unavailable", step=physical_step) from None
            if pilot_learning:
                checkpoint = json.dumps(decoded, allow_nan=False).encode("utf-8")
                request.ledger.checkpoint_pilot_step(scope, request.step, checkpoint)
            return decoded
        try:
            with requests.Session() as session:
                session.trust_env = False
                if local_learning and request.disconnected.is_set():
                    raise ACUInferenceError(502, "Local learning caller disconnected")
                response = session.post(
                    url, data=wire_payload, headers=headers,
                    allow_redirects=False, timeout=timeout,
                )
                if response.status_code in (401, 402, 403, 429):
                    raise ACUInferenceError(response.status_code, "ACU rejected the inference request")
                if response.status_code == 200:
                    result = response.json()
                    if isinstance(result, dict) and not matches_secret(
                        json.dumps(result, ensure_ascii=False).encode("utf-8"), credential, self._config.service_key,
                    ):
                        decoded = decode(result)
                        if pilot_learning:
                            checkpoint = json.dumps(decoded, allow_nan=False).encode("utf-8")
                            if len(checkpoint) > 256 * 1024:
                                raise ValueError("Pilot model result exceeds checkpoint size")
                            request.ledger.checkpoint_pilot_step(scope, request.step, checkpoint)
                        return decoded
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
            pass
        receipt = self.receipt(credential, call_key, request.operation_id if idle else None, physical_step)
        detail = "ACU inference result unavailable. Billing outcome is unknown or pending."
        if receipt["state"] == "completed":
            detail = "ACU settlement is confirmed and the inference result is unavailable."
        raise ACUInferenceError(502, detail, step=physical_step, receipt=receipt)

    async def _local_embedding(self, request, url, headers, wire_payload, remaining):
        if remaining <= 0 or request.disconnected.is_set():
            raise TimeoutError
        result = None
        async with create_task_group() as group:
            async def stop_on_disconnect():
                await request.disconnected.wait()
                group.cancel_scope.cancel()

            group.start_soon(stop_on_disconnect)
            try:
                with fail_after(remaining):
                    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=None) as client:
                        response = await client.post(url, headers=headers, content=wire_payload)
                    result = response
            except (httpx.HTTPError, TimeoutError):
                pass
            finally:
                group.cancel_scope.cancel()
        if result is None:
            raise TimeoutError
        if result.status_code != 200:
            status = result.status_code if result.status_code in (401, 402, 403, 429, 503, 504) else 502
            raise ACUInferenceError(status, "Local embedding result unavailable", step=request.step)
        data = result.json()
        if not isinstance(data, dict) or matches_secret(result.content, request.credential, self._config.service_key):
            raise ValueError("Invalid local embedding response")
        return data


class ACULLMClient(LLMClient):
    def __init__(self, relay: ACURelay, model: str):
        self._relay = relay
        self.model = model

    def complete(self, messages, temperature=0, top_p=1.0, max_tokens=4096) -> str:
        def decode(result: dict) -> str:
            content = result["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Invalid ACU chat response")
            return content.strip()

        return self._relay.post("chat/completions", {
            "model": self.model, "messages": messages, "temperature": temperature,
            "top_p": top_p, "max_tokens": max_tokens,
        }, timeout=ACU_CHAT_READ_TIMEOUT_SECONDS, decode=decode)


class ACUEmbeddingClient(EmbeddingClient):
    def __init__(self, relay: ACURelay, model: str, max_text_len: int):
        self._relay = relay
        self.model = model
        self._max_text_len = max_text_len

    def embed(self, text: str) -> list[float]:
        return self._embed_inputs([text], batch=False)[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_inputs(texts, batch=True)

    def _embed_inputs(self, texts: list[str], *, batch: bool) -> list[list[float]]:
        request = require_acu_request(for_inference=True)
        local = self.model == LOCAL_EMBEDDING_MODEL
        role = request.embedding_role if local else None
        if local and role not in ("query", "passage"):
            raise ACUInferenceError(403, "Local embedding requires a Router lifecycle role")
        if local:
            if request.disconnected.is_set():
                raise ACUInferenceError(502, "Local embedding caller disconnected")
            inputs = [role + ": " + (text[:min(self._max_text_len, 2048)] or "\n") for text in texts]
            timeout, batch_limit = (2, 2) if role == "query" else (13, 8)
            if role == "query" and request.embedding_deadline is None:
                request.embedding_deadline = monotonic() + LOCAL_QUERY_EMBEDDING_DEADLINE_SECONDS
        else:
            inputs = [text[:self._max_text_len] for text in texts]
            timeout, batch_limit = (120 if batch else 60), len(inputs)

        def embed_all(pending):
            vectors = []
            for start in range(0, len(pending), batch_limit):
                chunk = pending[start:start + batch_limit]
                vectors.extend(self._embed(chunk if batch else chunk[0], count=len(chunk), timeout=timeout))
            return vectors

        memo = request.operation_embeddings
        if memo is None:
            return embed_all(inputs)

        keys = [(self._relay.base_url, self.model, role, text) for text in inputs]
        vectors = {key: memo[key] for key in keys if key in memo}
        missing = list(dict.fromkeys(key for key in keys if key not in vectors))
        if missing:
            pending = [key[3] for key in missing]
            result = embed_all(pending)
            for key, embedding in zip(missing, result, strict=True):
                vector = tuple(embedding)
                vectors[key] = vector
                if len(memo) < _OPERATION_EMBEDDING_LIMIT:
                    memo[key] = vector
        return [list(vectors[key]) for key in keys]

    def _embed(self, inputs: str | list[str], count: int, timeout: int) -> list[list[float]]:
        def decode(result: dict) -> list[list[float]]:
            rows = sorted(result["data"], key=lambda item: item["index"])
            if [row["index"] for row in rows] == list(range(count)):
                vectors = [row["embedding"] for row in rows]
                if all(isinstance(vector, list) and vector for vector in vectors):
                    if self.model == LOCAL_EMBEDDING_MODEL and (
                        result.get("model") != self.model or any(len(vector) != 384 or not all(
                            type(value) in (int, float) and math.isfinite(value) for value in vector
                        ) for vector in vectors)
                    ):
                        raise ValueError("Invalid local embedding response")
                    return vectors
            raise ValueError("Invalid ACU embedding response")

        return self._relay.post("embeddings", {"model": self.model, "input": inputs}, timeout=timeout, decode=decode)
