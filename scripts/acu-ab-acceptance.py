#!/usr/bin/env python3
"""Run the capped acu-mem A/B acceptance against explicitly selected endpoints."""

import argparse
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from getpass import getpass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4


CHAT = "gpt-6-luna"
EMBEDDING = "text-embedding-3-small"
MODELS = {CHAT, EMBEDDING}
NORMALIZED_TOKEN_MODELS = MODELS | {"acu-auto", "acu-high"}
TOKEN_LIFETIME = 60 * 60
MAX_MODEL_STEPS = 64
OPERATIONS_PER_CALLER = 3
FACTS = {"A": "测试项目统一用 pnpm 安装依赖", "B": "测试项目统一用 yarn 安装依赖"}
QUERY = {"observation": "这个项目应该用什么包管理器？", "mode": "semantic_memory"}


class AcceptanceError(Exception):
    pass


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass
class Caller:
    alias: str
    dashboard: str = field(repr=False)
    tenant_key: str = field(repr=False)
    username: str = field(repr=False)
    token_id: int = field(default=0, repr=False)
    bearer: str = field(default="", repr=False)
    user_id: int = field(default=0, repr=False)
    billed_cny: Decimal = Decimal(0)

    @property
    def dashboard_headers(self):
        return {"Authorization": "Bearer " + self.dashboard}

    @property
    def relay_headers(self):
        return {"Authorization": "Bearer " + self.bearer, "X-API-Key": self.tenant_key}


def check(condition, message):
    if not condition:
        raise AcceptanceError(message)


def safe_origin(value):
    url = urlsplit(value)
    check(url.hostname and not (url.username or url.password or url.query or url.fragment)
          and url.path in ("", "/") and (url.scheme == "https"
          or (url.scheme == "http" and url.hostname in ("127.0.0.1", "::1"))), "unsupported origin")
    return value.rstrip("/")


def http(origin, method, path, headers=None, body=None):
    opener = build_opener(ProxyHandler({}), RejectRedirect())
    request = Request(origin + path, data=body, headers=headers or {}, method=method)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with opener.open(request, timeout=150 if method == "POST" else 15) as response:
            raw = response.read(16 * 1024 * 1024 + 1)
            check(len(raw) <= 16 * 1024 * 1024, "oversized acceptance response")
            return response.status, json.loads(raw, parse_float=Decimal) if raw else {}
    except HTTPError as error:
        error.close()
        return error.code, {}
    except (URLError, OSError, ValueError):
        raise AcceptanceError("HTTP result unavailable; retain the original operation") from None


def envelope(result):
    status, payload = result
    check(status == 200 and payload.get("success") is True, f"Console API rejected the request (HTTP {status})")
    return payload.get("data")


def encode(body):
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()


def token_balance(console, caller):
    token = envelope(http(console, "GET", f"/api/token/{caller.token_id}", caller.dashboard_headers))
    check(token["id"] == caller.token_id and token["user_id"] == caller.user_id and not token["unlimited_quota"],
          "dedicated Token ownership or limit changed")
    return token["remain_quota"], token["used_quota"]


def preflight(console, callers):
    for caller in callers:
        hdr = caller.dashboard_headers
        user = envelope(http(console, "GET", "/api/user/self", hdr))
        check(user["username"] == caller.username and user["role"] == 1 and user["group"] == "default"
              and user["quota"] > 0, "dashboard identity, funding or caller group is outside the reviewed scope")
        funding = envelope(http(console, "GET", "/api/subscription/self", hdr))
        check(not funding["subscriptions"] and funding["billing_preference"] != "subscription_only",
              "caller has an active subscription or subscription-only billing; preserve settings and stop")
        caller.user_id = user["id"]
    check(len({caller.user_id for caller in callers}) == len({caller.tenant_key for caller in callers})
          == len(callers) == 2, "A/B identities must be distinct")


def provisions(console, caller, name, quota, allow_ips):
    hdr = caller.dashboard_headers
    expires = int(time.time()) + TOKEN_LIFETIME
    envelope(http(console, "POST", "/api/token/", hdr, encode({
        "name": name, "expired_time": expires, "remain_quota": quota, "unlimited_quota": False,
        "model_limits_enabled": True, "model_limits": ",".join(sorted(MODELS)), "allow_ips": allow_ips,
    })))
    page = envelope(http(console, "GET", "/api/token/search?" + urlencode({"keyword": name}), hdr))
    matches = [item for item in page["items"] if item["name"] == name]
    check(len(matches) == 1, "could not resolve the new dedicated Token; inspect the reservation and stop")
    token = matches[0]
    check(token["user_id"] == caller.user_id and token["group"] in ("", "default") and token["status"] == 1
          and token["expired_time"] == expires and token["remain_quota"] == quota and token["used_quota"] == 0
          and not token["unlimited_quota"] and token["model_limits_enabled"]
          and (token.get("allow_ips") or "") == allow_ips
          and set(token["model_limits"].split(",")) == NORMALIZED_TOKEN_MODELS,
          "unexpected dedicated Token scope or allowance")
    return token["id"]


def verify_token(console, caller):
    key = envelope(http(console, "POST", f"/api/token/{caller.token_id}/key", caller.dashboard_headers))["key"]
    check(re.fullmatch(r"(?:sk-)?[A-Za-z0-9]{48}", key), "invalid relay Token format")
    caller.bearer = "sk-" + key.removeprefix("sk-")
    status, payload = http(console, "GET", "/v1/models", {"Authorization": "Bearer " + caller.bearer})
    check(status == 200 and MODELS <= {item["id"] for item in payload["data"]}, "caller models are unavailable")


def budget_for(prior, quota_unit, display_fx, retail_fx, caller_cap):
    check(re.fullmatch(r"[a-f0-9]{64}", prior["evidence_sha256"]), "prior cost evidence digest is required")
    main, private = (Decimal(prior[field]) for field in ("main_agent_cny", "private_acu_cny"))
    check(all(value.is_finite() and value >= 0 for value in (main, private)), "invalid reconciled prior charge")
    check(caller_cap.is_finite() and caller_cap > 0, "invalid approved caller cap")
    remaining = caller_cap - main - private
    margin = Decimal(OPERATIONS_PER_CALLER * MAX_MODEL_STEPS) / 2
    quota = (remaining * quota_unit / max(display_fx, retail_fx) - margin).to_integral_value(rounding=ROUND_DOWN)
    check(quota > 0, "no remaining authorized quota")
    return remaining, int(quota)


def receipt(plugmem, caller, operation, step):
    return http(plugmem, "GET", f"/api/v1/acu/operations/{operation}/steps/{step}", caller.relay_headers)


def consume(console, caller, request_id, quota_unit, fx, retail_book, retail_fx):
    path = "/api/log/self?" + urlencode({"type": 2, "request_id": request_id, "page_size": 10})
    page = envelope(http(console, "GET", path, caller.dashboard_headers))
    check(page["total"] == 1 and len(page["items"]) == 1, "receipt has no unique visible consumption row")
    row = page["items"][0]
    other = json.loads(row["other"], parse_float=Decimal)
    check(row["request_id"] == request_id and row["user_id"] == caller.user_id and row["token_id"] == caller.token_id
          and row["group"] == "default" and row["type"] == 2 and other.get("source") == "acu-mem"
          and other.get("billing_source") == "wallet"
          and row["model_name"] in MODELS and not other.get("acu_pending_finalize")
          and other.get("billing_status") != "unknown",
          "consumption identity, policy or settlement mismatch")
    model, count, output, quota = (row[key] for key in ("model_name", "prompt_tokens", "completion_tokens", "quota"))
    check(count > 0 and output >= 0 and quota >= 0, "invalid accounting counters")
    if model == EMBEDDING:
        check(other.get("actual_model") == EMBEDDING and output == 0 and other.get("cache_tokens", 0) == 0
              and other.get("model_ratio") == Decimal("0.005") and other.get("group_ratio") == 1,
              "unexpected embedding price, actual model or usage")
        expected = max(1, (count * Decimal("0.005")).to_integral_value(rounding=ROUND_HALF_UP))
        amount_cny = quota * fx / quota_unit
    else:
        breakdown = other["acu_cost_breakdown"]
        locked_fx = Decimal(breakdown["retail_fx_cny_per_usd"])
        amount_cny = Decimal(other["user_charge_cny"])
        reference = Decimal(breakdown["retail_reference_amount_cny"])
        multiplier = Decimal(breakdown["retail_model_multiplier"])
        cached = int(other["cached_input_tokens"])
        written = int(breakdown["retail_cache_creation_input_tokens"])
        mode = breakdown["retail_input_accounting_mode"]
        currency = breakdown["retail_reference_currency"]
        check(cached >= 0 and written >= 0 and mode in ("includes_cached", "excludes_cached")
              and currency in ("USD", "CNY"), "unknown retail usage or currency semantics")
        uncached = count if mode == "excludes_cached" else count - cached - written
        check(uncached >= 0, "invalid cached token counters")
        prices = breakdown["retail_reference_prices"]
        exact_reference = (uncached * Decimal(prices["inputPricePerMillion"])
                           + output * Decimal(prices["outputPricePerMillion"])
                           + (cached * Decimal(prices["cachedInputPricePerMillion"]) if cached else 0)
                           + (written * Decimal(prices["cacheWritePricePerMillion"]) if written else 0)) / 1_000_000
        if currency == "USD":
            exact_reference *= locked_fx
        check(other.get("acu_billing_status") == "finalized" and breakdown["retail_price_version"] == retail_book
              and locked_fx == retail_fx and amount_cny > 0 and multiplier > 0
              and exact_reference.quantize(Decimal("1e-10"), rounding=ROUND_HALF_UP) == reference
              and (exact_reference * multiplier).quantize(Decimal("1e-10"), rounding=ROUND_HALF_UP) == amount_cny,
              "chat charge does not match the locked retail snapshot")
        expected = (amount_cny / locked_fx * quota_unit).to_integral_value(rounding=ROUND_HALF_UP)
    check(quota == expected, "consumption quota differs from precise amount and rounding rule")
    return quota, amount_cny, {"model": model, "input": count, "output": output, "quota": quota,
                               "cached_input": int(other.get("cached_input_tokens", 0)),
                               "cny": str(amount_cny), "source": "acu-mem", "billing_source": "wallet"}


def require_token_drain(gate, caller):
    try:
        result = subprocess.run([sys.executable, str(gate), "--user-id", str(caller.user_id),
                                 "--token-id", str(caller.token_id)], check=True, text=True,
                                capture_output=True, timeout=450)
        counts = json.loads(result.stdout)
        check(set(counts) == {"missing_requests", "missing_learning", "learning", "background_window",
                             "requests", "outbox", "private_learning", "private_outbox", "model_settlement"}
              and all(type(count) is int and count == 0 for count in counts.values()),
              "Token drain unverified; retain both dedicated Tokens and reconcile")
    except (subprocess.SubprocessError, OSError, ValueError, TypeError):
        raise AcceptanceError("Token drain unverified; retain both dedicated Tokens and reconcile") from None
    return counts


def run(console, plugmem, callers, restart, audit, retail_book, retail_fx, prior, caller_cap, token_drain,
        allow_ips="", receipt_timeout=45):
    def evidence(**event):
        audit.write(json.dumps(event, ensure_ascii=False) + "\n")
        audit.flush()
        os.fsync(audit.fileno())

    status_data = envelope(http(console, "GET", "/api/status"))
    quota_unit = Decimal(status_data["quota_per_unit"])
    fx = Decimal(status_data["usd_exchange_rate"])
    check(quota_unit == 500_000 and fx.is_finite() and fx > 0 and retail_fx.is_finite() and retail_fx > 0
          and not status_data["enable_batch_update"],
          "unexpected quota conversion or asynchronous billing")
    check(set(prior) == {caller.alias for caller in callers}, "reviewed prior charges must cover both callers")
    caps = {caller.alias: budget_for(prior[caller.alias], quota_unit, fx, retail_fx, caller_cap)
            for caller in callers}
    preflight(console, callers)
    evidence(stage="preflight", quota_per_usd=str(quota_unit), display_cny_per_usd=str(fx),
             retail_cny_per_usd=str(retail_fx), retail_book=retail_book, cap_cny=str(2 * caller_cap))
    for caller in callers:
        cap, quota = caps[caller.alias]
        name = "acu-mem-accept-" + uuid4().hex
        evidence(caller=caller.alias, stage="token_reserved", token_name=name, quota=quota, cap_cny=str(cap),
                 prior_evidence_sha256=prior[caller.alias]["evidence_sha256"])
        caller.token_id = provisions(console, caller, name, quota, allow_ips)
        evidence(caller=caller.alias, stage="token_created", token_id=caller.token_id)
        verify_token(console, caller)
    graph = "acuaccept-" + uuid4().hex
    graph_path = f"/api/v1/graphs/{graph}"
    last_receipts = {}
    seen = set()

    def operation(caller, action, payload):
        remain_before, used_before = token_balance(console, caller)
        key, raw = str(uuid4()), encode(payload)
        evidence(caller=caller.alias, stage="reserved", graph=graph, action=action, operation=key,
                 body_sha256=sha256(raw).hexdigest())
        try:
            status, response = http(plugmem, "POST", f"{graph_path}/{action}",
                                    {**caller.relay_headers, "Idempotency-Key": key}, raw)
        except AcceptanceError:
            status, response = 0, {}
        evidence(caller=caller.alias, stage="operation", operation=key, status=status)
        total = 0
        for step in range(1, MAX_MODEL_STEPS + 1):
            deadline = time.monotonic() + receipt_timeout
            code, result = receipt(plugmem, caller, key, step)
            while code == 200 and result.get("state") == "pending" and time.monotonic() < deadline:
                time.sleep(0.5)
                code, result = receipt(plugmem, caller, key, step)
            if code == 404:
                break
            request_id = result.get("request_id", "")
            valid_id = re.fullmatch(r"acu-mem-[A-Za-z0-9_-]{1,48}", request_id)
            state = result.get("state")
            evidence(caller=caller.alias, stage="receipt", operation=key, step=step, status=code,
                     state=state if state in ("unknown", "pending", "completed") else "unavailable",
                     request_id=request_id if valid_id else None)
            check(code == 200 and state == "completed" and valid_id and request_id not in seen,
                  "model receipt is ambiguous; preserve the original claim and reconcile")
            seen.add(request_id)
            quota, cny, details = consume(console, caller, request_id, quota_unit, fx, retail_book, retail_fx)
            evidence(caller=caller.alias, stage="accounted", operation=key, step=step, **details)
            total += quota
            caller.billed_cny += cny
            last_receipts[caller.alias] = (key, step, request_id)
        else:
            raise AcceptanceError("unexpected number of reserved steps")
        check(status == 200 and step > 1, "operation result unavailable; do not redispatch")
        remain_after, used_after = token_balance(console, caller)
        check(0 <= remain_after and (remain_before - remain_after, used_after - used_before) == (total, total)
              and caller.billed_cny <= caps[caller.alias][0], "dedicated Token or cap did not reconcile to that operation")
        return response

    for caller in callers:
        code, _ = http(plugmem, "POST", "/api/v1/graphs", caller.relay_headers, encode({"graph_id": graph}))
        check(code == 201, "could not create isolated acceptance graph")
        operation(caller, "memories", {"mode": "structured", "semantic": [
            {"semantic_memory": FACTS[caller.alias], "tags": ["package-manager"]},
        ]})
    restart()
    for index, caller in enumerate(callers):
        facts = operation(caller, "retrieve", QUERY)["variables"]["semantic_memory"]
        own, other = FACTS[caller.alias], FACTS[callers[1 - index].alias]
        check(own in facts and other not in facts, "persistent graph recall is wrong or crosses tenants")
        answer = operation(caller, "reason", QUERY)["reasoning"].lower()
        check(("pnpm" if caller.alias == "A" else "yarn") in answer
              and ("yarn" if caller.alias == "A" else "pnpm") not in answer, "reason result is wrong or crosses tenants")
        evidence(caller=caller.alias, stage="recalled", fact=own)
    for index, caller in enumerate(callers):
        key, step, request_id = last_receipts[caller.alias]
        other = callers[1 - index]
        swapped = Caller(other.alias, other.dashboard, caller.tenant_key, other.username, bearer=other.bearer)
        check(receipt(plugmem, swapped, key, step)[0] == 404, "other caller could read a receipt")
        path = "/api/log/self?" + urlencode({"type": 2, "request_id": request_id})
        check(envelope(http(console, "GET", path, other.dashboard_headers))["total"] == 0,
              "other caller could read a consumption record")
    for caller in callers:
        evidence(caller=caller.alias, stage="token_drained", counts=require_token_drain(token_drain, caller))
    for caller in callers:
        envelope(http(console, "DELETE", f"/api/token/{caller.token_id}", caller.dashboard_headers))
        key, step, _ = last_receipts[caller.alias]
        deadline = time.monotonic() + 10
        revoked, _ = http(console, "GET", "/v1/models", {"Authorization": "Bearer " + caller.bearer})
        while revoked == 200 and time.monotonic() < deadline:
            time.sleep(0.5)
            revoked, _ = http(console, "GET", "/v1/models", {"Authorization": "Bearer " + caller.bearer})
        code, result = receipt(plugmem, caller, key, step)
        check(revoked == 401 and code == 200 and result.get("state") == "unknown" and "request_id" not in result,
              "revoked Token still works or receipt denial is unverified")
        evidence(caller=caller.alias, stage="revoked", model_list=revoked, receipt="unknown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", required=True)
    parser.add_argument("--plugmem", required=True)
    parser.add_argument("--retail-book", required=True)
    parser.add_argument("--retail-fx", type=Decimal, required=True)
    parser.add_argument("--private-audit", type=Path, required=True)
    parser.add_argument("--reviewed-prior-charges", type=Path, required=True)
    parser.add_argument("--caller-cap-cny", type=Decimal, required=True)
    parser.add_argument("--allow-ips", default="", help="Reviewed Token IP restrictions for both verification and relay")
    parser.add_argument("--token-drain", required=True, type=Path,
                        help="Reviewed Router scripts/acu-mem-acceptance-drain.py for the selected stack")
    parser.add_argument("--authorized-capped-run", action="store_true", required=True)
    args = parser.parse_args()
    token_drain = args.token_drain.resolve(strict=True)
    check(token_drain.is_file(), "a reviewed host-local Token drain gate is required")
    check(sys.stdin.isatty(), "run with a private interactive terminal")
    callers = [Caller(alias, getpass(f"{alias} dashboard session or PAT: ").strip(),
                      getpass(f"{alias} PlugMem tenant key: ").strip(), getpass(f"{alias} approved username: ").strip())
               for alias in FACTS]

    def restart():
        check(input("Restart only PlugMem with the same Chroma and ledger, then type restarted: ") == "restarted",
              "restart acknowledgement missing")

    descriptor = os.open(args.private_audit, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as audit:
        prior = json.loads(args.reviewed_prior_charges.read_text(), parse_float=Decimal)
        run(safe_origin(args.console), safe_origin(args.plugmem), callers, restart, audit,
            args.retail_book, args.retail_fx, prior, args.caller_cap_cny, token_drain, args.allow_ips)
    print("A/B completed. Retain the private reconciliation artifact.")


if __name__ == "__main__":
    try:
        main()
    except AcceptanceError as error:
        sys.exit(f"Acceptance stopped. {error}")
    except (KeyError, ValueError, TypeError, ArithmeticError, OSError):
        sys.exit("Acceptance stopped. Unexpected configuration or response. Retain the private audit and reconcile.")
