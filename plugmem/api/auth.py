"""API key authentication middleware."""
from __future__ import annotations

import json
import logging
import re
from hashlib import sha256
from hmac import compare_digest
from math import ceil
from time import monotonic

from anyio import CapacityLimiter, Event, WouldBlock, create_task_group, to_thread
from fastapi import Depends, HTTPException, Security, status
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from pydantic import ValidationError

from plugmem.api.dependencies import get_acu_ledger, get_config
from plugmem.api.schemas import RouterPromotionRequest
from plugmem.clients.acu import ACUInferenceError, ACURelay, ACURequest, IDLE_GRANT, current_acu_request, require_acu_request
from plugmem.clients.acu_state import matches_secret
from plugmem.config import PlugMemConfig

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_header = re.compile(rb"Bearer ((?:sk-)?[A-Za-z0-9]{48})", re.IGNORECASE)
_uuid4 = r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
_inference_path = re.compile(r"/api/v1/(?:extract|graphs/[^/]+/(?:memories|retrieve|reason|recall_trace|consolidate))")
_receipt_path = re.compile(rf"/api/v1/acu/operations/({_uuid4})/steps/([1-9][0-9]{{0,8}})")
_router_path = re.compile(r"/api/v1/internal/router/users/([1-9][0-9]{0,17})/(retrieve|memories)")
_router_operation_path = re.compile(rf"/api/v1/internal/router/users/([1-9][0-9]{{0,17}})/operations/({_uuid4})")
_router_health = "/api/v1/internal/router/health"
_idle_path = re.compile(rf"/api/v1/internal/router/users/([1-9][0-9]{{0,17}})/idle/(memories|grants|operations/({_uuid4}))")
_max_operation_bytes = 16 * 1024 * 1024
_learning_retry_protocol = "acu-mem-learning-retry-v1"
_pilot_learning_interval_seconds = 60
lifecycle_logger = logging.getLogger("uvicorn.error.plugmem")


def _log_router_operation(request: ACURequest, endpoint: str, *, idle: bool = False) -> None:
    stats = request.stats
    elapsed_ms = round((monotonic() - stats.started) * 1000)
    outcome = stats.outcome
    if outcome is None:
        if stats.status == 409:
            outcome = "conflict"
        elif request.operation_id is None:
            outcome = "gate_rejected" if stats.status < 500 else "unavailable"
        elif request.graph_write_started:
            outcome = "write_failed"
        else:
            outcome = "inference_failed" if request.step else "request_failed"
    if request.operation_id is None:
        lifecycle_logger.info(
            "acu_mem_%s outcome=%s trigger=%s status=%d elapsed_ms=%d",
            "recall" if endpoint == "retrieve" else "promotion", outcome,
            "online" if endpoint == "retrieve" else "idle" if idle else "compact", stats.status, elapsed_ms,
        )
    elif endpoint == "retrieve":
        lifecycle_logger.info(
            "acu_mem_recall operation=%s semantic_selected=%d procedural_selected=%d "
            "history_semantic_selected=%d history_procedural_selected=%d "
            "outcome=%s injection_ready=%d status=%d elapsed_ms=%d",
            request.operation_id, stats.semantic_selected, stats.procedural_selected,
            stats.history_semantic_selected, stats.history_procedural_selected,
            outcome, stats.injection_ready, stats.status, elapsed_ms,
        )
    else:
        lifecycle_logger.info(
            "acu_mem_promotion operation=%s semantic_written=%d procedural_written=%d "
            "outcome=%s trigger=%s candidates=%d extracted=%d status=%d elapsed_ms=%d",
            request.operation_id, stats.semantic_written, stats.procedural_written,
            outcome, "idle" if idle else "compact", stats.candidates, stats.extracted,
            stats.status, elapsed_ms,
        )


def _json_contains_secret(raw: bytes, bearer: str, service_key: str) -> bool:
    if matches_secret(raw, bearer, service_key):
        return True
    try:
        decoded = json.dumps(json.loads(raw), ensure_ascii=True).encode("ascii")
    except (ValueError, RecursionError):
        return False
    return matches_secret(decoded, bearer, service_key)


class ACURequestMiddleware:
    def __init__(self, app):
        self.app = app
        self.local_recalls = CapacityLimiter(4)
        self.local_writes = CapacityLimiter(1)
        self.next_learning = {}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/v1/"):
            await self.app(scope, receive, send)
            return
        config = get_config().acu
        if scope["path"] == _router_health:
            keys = [value for name, value in scope.get("headers", []) if name == b"x-api-key"]
            if not config or not config.router_key or len(keys) != 1 or not compare_digest(keys[0], config.router_key.encode("ascii")):
                await JSONResponse({"detail": "A Router API key is required"}, status_code=401)(scope, receive, send)
                return
            if scope["method"] != "GET":
                await JSONResponse({"detail": "Method not allowed"}, status_code=405)(scope, receive, send)
                return
            await self.app({**scope, "path": "/api/v1/health", "raw_path": b"/api/v1/health"}, receive, send)
            return
        if config is None or scope["path"] == "/api/v1/health":
            await self.app(scope, receive, send)
            return
        if match := _idle_path.fullmatch(scope["path"]):
            await self.idle(scope, receive, send, config, match)
            return
        if scope["path"].startswith("/api/v1/demo/"):
            await JSONResponse({"detail": "Demo unavailable in ACU mode"}, status_code=404)(scope, receive, send)
            return

        headers = scope.get("headers", [])
        keys = [value for name, value in headers if name == b"x-api-key"]
        authorization = [value for name, value in headers if name == b"authorization"]
        tenant = None
        router_path = _router_path.fullmatch(scope["path"])
        router_operation = _router_operation_path.fullmatch(scope["path"])
        if router_match := router_path or router_operation:
            if not config.router_key or len(keys) != 1 or not compare_digest(keys[0], config.router_key.encode("ascii")):
                await JSONResponse({"detail": "A Router API key is required"}, status_code=401)(scope, receive, send)
                return
            if scope["method"] != ("POST" if router_path else "GET"):
                await JSONResponse({"detail": "Method not allowed"}, status_code=405)(scope, receive, send)
                return
            tenant = config.router_tenant(router_match[1], [value for name, value in headers if name == b"x-acu-mem-enrollment"])
            if tenant is None:
                await JSONResponse({"detail": "ACU Router graph unavailable"}, status_code=404)(scope, receive, send)
                return
        elif len(keys) == 1:
            for name, key in config.tenant_keys.items():
                if compare_digest(keys[0], key.encode("ascii")):
                    tenant = name
        bearer = _bearer_header.fullmatch(authorization[0]) if len(authorization) == 1 else None
        if tenant is None or bearer is None:
            await JSONResponse(
                {"detail": "A tenant API key and caller ACU bearer token are required"}, status_code=401,
            )(scope, receive, send)
            return

        caller = "sk-" + bearer[1][-48:].decode("ascii")
        if compare_digest(config.service_key.removeprefix("sk-"), caller[3:]):
            await JSONResponse({"detail": "A distinct caller ACU Token is required"}, status_code=401)(scope, receive, send)
            return
        local_embedding = config.uses_local_embedding(tenant)
        if local_embedding and not (router_path or router_operation or _receipt_path.fullmatch(scope["path"])):
            await JSONResponse({"detail": "Local embedding pilot uses Router lifecycle routes"}, status_code=404)(scope, receive, send)
            return
        request = ACURequest(tenant=tenant, bearer=caller, router_lifecycle=router_path is not None)
        marker = current_acu_request.set(request)
        sanitized_scope = {**scope, "headers": [
            (name, value) for name, value in headers
            if name not in {b"authorization", b"x-api-key", b"idempotency-key"} and not name.startswith(b"x-acu-")
        ]}

        async def send_without_credentials(message):
            if message["type"] == "http.response.start":
                request.stats.status = message["status"]
                request.revoke()
                message = {**message, "headers": [
                    (name, value) for name, value in message.get("headers", []) if name != b"cache-control"
                ] + [(b"cache-control", b"no-store")]}
            await send(message)

        try:
            if router_operation:
                ledger = get_acu_ledger(config.state_path)
                caller_mac = ledger.caller_mac(config.service_key, tenant, caller)
                operation_status = await to_thread.run_sync(
                    ledger.operation_status, (tenant, router_operation[2]), caller_mac,
                )
                if operation_status is None and local_embedding:
                    response = JSONResponse({"state": "not_found", "protocol": _learning_retry_protocol}, status_code=404)
                elif operation_status in (None, "unavailable"):
                    response = JSONResponse({"detail": "ACU operation unavailable"}, status_code=404)
                elif operation_status == "retryable" and local_embedding:
                    response = JSONResponse({"state": "retryable", "protocol": _learning_retry_protocol})
                else:
                    response = JSONResponse({"state": "completed" if operation_status == "completed" else "reserved"})
                await response(sanitized_scope, receive, send_without_credentials)
                return
            if router_path and scope["method"] == "POST":
                graph_path = "/api/v1/graphs/router/" + ("promotion" if router_path[2] == "memories" else "retrieve")
                if not local_embedding:
                    await self.run_operation(sanitized_scope, receive, send_without_credentials, config, request, headers, graph_path=graph_path)
                    return
                request.embedding_role = "query" if router_path[2] == "retrieve" else "passage"
                if request.embedding_role == "passage":
                    await self.run_operation(sanitized_scope, receive, send_without_credentials, config, request, headers, graph_path=graph_path)
                    return
                try:
                    self.local_recalls.acquire_nowait()
                except WouldBlock:
                    await JSONResponse({"detail": "Local embedding lifecycle is busy"}, status_code=429)(sanitized_scope, receive, send_without_credentials)
                    return
                try:
                    await self.run_operation(sanitized_scope, receive, send_without_credentials, config, request, headers, graph_path=graph_path)
                finally:
                    self.local_recalls.release()
                return
            receipt = _receipt_path.fullmatch(scope["path"]) if scope["method"] == "GET" else None
            if receipt:
                ledger = get_acu_ledger(config.state_path)
                caller_mac = ledger.caller_mac(config.service_key, tenant, caller)
                step = int(receipt[2])
                call_key = await to_thread.run_sync(ledger.find_step, (tenant, receipt[1]), caller_mac, step)
                if call_key is None:
                    response = JSONResponse({"detail": "ACU model step unavailable"}, status_code=404)
                else:
                    result = await to_thread.run_sync(ACURelay(config).receipt, caller, call_key)
                    response = JSONResponse(result)
                await response(sanitized_scope, receive, send_without_credentials)
                return
            if scope["method"] == "POST" and _inference_path.fullmatch(scope["path"]):
                await self.run_operation(sanitized_scope, receive, send_without_credentials, config, request, headers)
            else:
                await self.app(sanitized_scope, receive, send_without_credentials)
        finally:
            request.revoke()
            current_acu_request.reset(marker)
            if router_path:
                _log_router_operation(request, router_path[2])

    async def idle(self, scope, receive, send, config, match):
        user, endpoint, receipt = match.groups()
        headers = scope.get("headers", [])
        keys = [value for name, value in headers if name == b"x-api-key"]
        graph = "router"

        async def reply(code, data):
            await JSONResponse(data, status_code=code, headers={"Cache-Control": "no-store"})(scope, receive, send)

        if not config.router_key or len(keys) != 1 or not compare_digest(keys[0], config.router_key.encode("ascii")):
            await reply(401, {"detail": "A Router API key is required"})
            return
        tenant = config.router_tenant(user, [value for name, value in headers if name == b"x-acu-mem-enrollment"])
        if not tenant:
            await reply(404, {"detail": "ACU Router graph unavailable"})
            return
        if scope["method"] != ("GET" if receipt else "POST") or scope.get("query_string"):
            await reply(400, {"detail": "Invalid idle request"})
            return
        bearers = [value for name, value in headers if name == b"authorization"]
        grants = [value.decode("ascii", errors="replace") for name, value in headers if name == b"x-acu-mem-idle-grant"]
        bearer = _bearer_header.fullmatch(bearers[0]) if len(bearers) == 1 else None
        if endpoint != "grants":
            if bearers or len(grants) != 1 or not IDLE_GRANT.fullmatch(grants[0]):
                await reply(401, {"detail": "An idle grant is required"})
                return
            request = ACURequest(tenant=tenant, bearer=None, idle_grant=grants[0], router_lifecycle=True)
        else:
            if grants or bearer is None:
                await reply(401, {"detail": "A caller Token is required"})
                return
            caller = "sk-" + bearer[1][-48:].decode("ascii")
            if compare_digest(config.service_key.removeprefix("sk-"), caller[3:]):
                await reply(401, {"detail": "A distinct caller Token is required"})
                return
            request = ACURequest(tenant=tenant, bearer=caller, router_lifecycle=True)
        credential = request.credential
        relay = ACURelay(config)
        marker = current_acu_request.set(request)

        async def send_private(message):
            if message["type"] == "http.response.start":
                request.stats.status = message["status"]
                request.revoke()
                message = {**message, "headers": [
                    (name, value) for name, value in message.get("headers", []) if name != b"cache-control"
                ] + [(b"cache-control", b"no-store")]}
            await send(message)

        try:
            if receipt:
                ledger = get_acu_ledger(config.state_path)
                mac = ledger.idle_mac(config.service_key, tenant, credential)
                state = await to_thread.run_sync(ledger.operation_status, (tenant, receipt), mac)
                if state in ("completed", "reserved"):
                    await reply(200, {"state": state})
                else:
                    await reply(404, {"detail": "ACU operation unavailable"})
                return
            if endpoint == "grants":
                body = bytearray()
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    body.extend(message.get("body", b""))
                    if len(body) > 4096:
                        await reply(413, {"detail": "Grant request is too large"})
                        return
                    if not message.get("more_body"):
                        break
                try:
                    payload = json.loads(body)
                except (ValueError, RecursionError):
                    payload = None
                if not isinstance(payload, dict) or payload.get("user_id") != user or payload.get("graph_id") != graph or _json_contains_secret(body, credential, config.service_key):
                    await reply(400, {"detail": "Invalid idle grant request"})
                    return
                issued = await to_thread.run_sync(relay.mint_idle, credential, payload)
                await reply(200, {"grant": issued})
                return
            sanitized = {**scope, "headers": [
                (name, value) for name, value in headers
                if name not in {b"authorization", b"x-api-key", b"idempotency-key"} and not name.startswith(b"x-acu-")
            ]}
            if config.uses_local_embedding(tenant):
                request.embedding_role = "passage"
            await self.run_operation(sanitized, receive, send_private, config, request, headers,
                                     graph_path=f"/api/v1/graphs/{graph}/promotion", idle_scope=(user, graph))
        except ACUInferenceError as error:
            request.stats.status = error.status
            await reply(error.status, {"detail": str(error)})
        finally:
            request.revoke()
            current_acu_request.reset(marker)
            if endpoint == "memories":
                _log_router_operation(request, endpoint, idle=True)

    async def run_operation(self, scope, receive, send, config, request, headers, graph_path=None, idle_scope=None):
        ids = [value.decode("ascii", errors="replace") for name, value in headers if name == b"idempotency-key"]
        if len(ids) != 1 or not re.fullmatch(_uuid4, ids[0]) or scope.get("query_string"):
            await JSONResponse({"detail": "Use one lowercase UUIDv4 Idempotency-Key and no query string"},
                               status_code=400)(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                request.stats.outcome = "disconnected"
                request.stats.status = 499
                return
            body.extend(message.get("body", b""))
            if len(body) > _max_operation_bytes:
                await JSONResponse({"detail": "ACU operation input is too large"}, status_code=413)(scope, receive, send)
                return
            if not message.get("more_body"):
                break
        raw = bytes(body)
        bearer = request.credential
        if _json_contains_secret(raw, bearer, config.service_key) or (
            graph_path and _json_contains_secret(raw, bearer, config.router_key)
        ):
            await JSONResponse({"detail": "Credentials belong in authentication headers"}, status_code=400)(scope, receive, send)
            return
        local_write = False
        if graph_path == "/api/v1/graphs/router/promotion":
            try:
                promotion = RouterPromotionRequest.model_validate_json(raw)
            except ValidationError:
                await JSONResponse({"detail": "Invalid Router promotion request"}, status_code=422)(scope, receive, send)
                return
            request.stats.candidates = len(promotion.candidates)
            local_write = bool(promotion.candidates) and request.embedding_role == "passage"
        if local_write:
            try:
                self.local_writes.acquire_nowait()
            except WouldBlock:
                await JSONResponse({"detail": "Local embedding lifecycle is busy", "code": "acu_mem_learning_busy"},
                                   status_code=429)(scope, receive, send)
                return
        try:
            await self.run_reserved_operation(scope, receive, send, config, request, graph_path, idle_scope,
                                              ids[0], raw, bearer, local_write)
        finally:
            if local_write:
                self.local_writes.release()

    async def run_reserved_operation(self, scope, receive, send, config, request, graph_path, idle_scope,
                                     operation_id, raw, bearer, local_write):
        ledger = get_acu_ledger(config.state_path)
        operation = (request.tenant, operation_id)
        request_hash = sha256(b"POST\n" + scope["path"].encode("utf-8") + b"\n" + raw).digest()
        if idle_scope:
            user, graph = idle_scope
            await to_thread.run_sync(ACURelay(config).validate_idle, bearer, {
                "user_id": user, "graph_id": graph, "operation_id": operation_id, "payload_sha256": sha256(raw).hexdigest(),
            })
        caller_mac = (ledger.idle_mac if idle_scope else ledger.caller_mac)(config.service_key, request.tenant, bearer)
        pilot_learning = local_write and not idle_scope
        if pilot_learning:
            existing = await to_thread.run_sync(ledger.operation_status, operation, caller_mac)
            if existing is None:
                now = monotonic()
                next_learning = self.next_learning.get(request.tenant, 0.0)
                if now < next_learning:
                    await JSONResponse({"detail": "Local embedding lifecycle is busy", "code": "acu_mem_learning_busy"},
                                       status_code=429, headers={"Retry-After": str(ceil(next_learning - now))})(scope, receive, send)
                    return
                self.next_learning[request.tenant] = now + _pilot_learning_interval_seconds
        state, result, step_count = await to_thread.run_sync(ledger.begin, operation, caller_mac, request_hash, pilot_learning)
        if state == "conflict":
            await JSONResponse({"detail": "ACU operation ID is already bound"}, status_code=409)(scope, receive, send)
            return
        if state == "existing":
            request.stats.outcome = "duplicate" if result is not None else "reserved"
            response = Response(result, media_type="application/json") if result is not None else JSONResponse({
                "detail": "ACU operation was already reserved and its result is unavailable",
                "state": "operation_result_unavailable", "step_count": step_count,
            }, status_code=409)
            await response(scope, receive, send)
            return

        request.ledger = ledger
        request.operation_id = operation_id
        delivered = False
        response_start = None

        async def receive_body():
            nonlocal delivered
            if delivered:
                if request.embedding_role:
                    await request.disconnected.wait()
                    return {"type": "http.disconnect"}
                return await receive()
            delivered = True
            return {"type": "http.request", "body": raw, "more_body": False}

        async def checkpoint_response(message):
            nonlocal response_start
            if message["type"] == "http.response.start":
                if request.disconnected.is_set() and message["status"] != 200:
                    request.stats.outcome = "disconnected"
                request.revoke()
                if message["status"] == 200:
                    response_start = message
                    return
                if pilot_learning:
                    if request.retryable_step is not None and not request.graph_write_started and not request.disconnected.is_set():
                        await to_thread.run_sync(ledger.mark_pilot_retry, operation, request.retryable_step)
                    else:
                        await to_thread.run_sync(ledger.clear_pilot_checkpoints, operation)
            if message["type"] == "http.response.body" and response_start is not None:
                result = message.get("body", b"")
                if message.get("more_body") or _json_contains_secret(result, bearer, config.service_key):
                    raise RuntimeError("ACU operation response could not be checkpointed safely")
                if len(result) <= _max_operation_bytes:
                    await to_thread.run_sync(ledger.complete, operation, result)
                await send(response_start)
                response_start = None
            await send(message)

        if graph_path:
            scope = {**scope, "path": graph_path, "raw_path": graph_path.encode("ascii")}
        if not request.embedding_role:
            await self.app(scope, receive_body, checkpoint_response)
            return

        async def watch_disconnect():
            while (await receive())["type"] != "http.disconnect":
                continue
            request.disconnected.set()

        async with create_task_group() as group:
            group.start_soon(watch_disconnect)
            try:
                await self.app(scope, receive_body, checkpoint_response)
            finally:
                if pilot_learning and request.disconnected.is_set():
                    await to_thread.run_sync(ledger.clear_pilot_checkpoints, operation)
                group.cancel_scope.cancel()


async def require_api_key(
    api_key: str | None = Security(_api_key_header),
    config: PlugMemConfig = Depends(get_config),
) -> None:
    """Validate the API key if one is configured.

    If ``config.api_key`` is ``None`` or empty, authentication is disabled
    and all requests are allowed through.
    """
    if config.acu:
        require_acu_request()
        return
    if not config.api_key:
        return
    if api_key != config.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
