from contextlib import ExitStack
from decimal import Decimal
import json
import os
import runpy
import secrets
import socket
import time
from hashlib import sha256
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.test_acu_persistence import ROOT, run_plugmem, run_relay


acceptance = runpy.run_path(str(ROOT / "scripts/acu-ab-acceptance.py"))


@pytest.mark.parametrize("pending", [False, True])
def test_token_drain_requires_all_zero_counts(tmp_path, pending):
    caller = acceptance["Caller"]("A", "test-dashboard", "test-key", "alice", token_id=21, user_id=11)
    counts = dict.fromkeys(("missing_requests", "missing_learning", "learning", "background_window",
                            "requests", "outbox", "private_learning", "private_outbox", "model_settlement"), 0)
    counts["private_learning"] = int(pending)
    gate = tmp_path / "gate.py"
    gate.write_text("import sys\n"
                    "assert sys.argv[1:] == ['--user-id', '11', '--token-id', '21']\n"
                    f"print({json.dumps(json.dumps(counts))})\n")
    if pending:
        with pytest.raises(acceptance["AcceptanceError"], match="Token drain"):
            acceptance["require_token_drain"](gate, caller)
    else:
        assert acceptance["require_token_drain"](gate, caller) == counts


@pytest.mark.parametrize("ambiguous,blocked", [(False, False), (True, False), (False, True)])
def test_capped_acceptance_with_chroma_and_console_fixture(tmp_path, ambiguous, blocked):
    callers = [acceptance["Caller"](alias, secrets.token_urlsafe(32), secrets.token_urlsafe(32), f"caller-{index}")
               for index, alias in enumerate(acceptance["FACTS"], start=1)]
    credentials = {caller.alias: {"tenantKey": caller.tenant_key, "acuToken": "sk-" + secrets.token_hex(24)}
                   for caller in callers}
    user_ids = {caller.alias: 100 + index for index, caller in enumerate(callers, start=1)}
    account_balances = {caller.alias: 6900 for caller in callers}
    token_balances = {caller.alias: 6800 for caller in callers}
    calls = []
    consumed = {}
    pending = set()
    deleted = set()
    tokens = {}
    next_token_id = 200
    processes = []
    service_key = secrets.token_urlsafe(32)
    prior = {caller.alias: {"main_agent_cny": "0.10", "private_acu_cny": f"0.0{number}",
                            "evidence_sha256": sha256(caller.alias.encode()).hexdigest()}
             for number, caller in enumerate(callers, start=1)}
    real_http = acceptance["run"].__globals__["http"]
    console = "https://console.fixture.invalid"
    gate_reads = []

    def gate(gate, caller):
        assert gate == tmp_path / "router-drain.py"
        assert tokens[caller.token_id]["user_id"] == caller.user_id
        assert not deleted
        gate_reads.append(caller.alias)
        if blocked and caller.alias == "B":
            raise acceptance["AcceptanceError"]("Token drain unverified")
        return {"learning": 0}

    def envelope(data):
        return 200, {"success": True, "data": data}

    def fixture_http(origin, method, path, headers=None, body=None):
        if origin == console:
            if path == "/api/status":
                return envelope({"quota_per_unit": 500000, "usd_exchange_rate": 7, "enable_batch_update": False})
            caller = next(item for item in callers if headers["Authorization"] in (
                "Bearer " + item.dashboard, "Bearer " + credentials[item.alias]["acuToken"]))
            if path == "/api/user/self":
                return envelope({"id": user_ids[caller.alias], "username": caller.username, "role": 1, "group": "default", "quota": account_balances[caller.alias]})
            if path == "/api/subscription/self":
                return envelope({"billing_preference": "subscription_first", "subscriptions": []})
            if path == "/api/token/" and method == "POST":
                nonlocal next_token_id
                data = json.loads(body)
                assert set(data["model_limits"].split(",")) == acceptance["MODELS"]
                next_token_id += 1
                token = {**data, "id": next_token_id, "user_id": user_ids[caller.alias], "group": "default",
                         "status": 1, "used_quota": 0,
                         "model_limits": ",".join(acceptance["NORMALIZED_TOKEN_MODELS"])}
                tokens[next_token_id] = token
                token_balances[caller.alias] = data["remain_quota"]
                return envelope(None)
            if path.startswith("/api/token/search?"):
                keyword = parse_qs(urlsplit(path).query)["keyword"][0]
                items = [token for token in tokens.values() if token["name"] == keyword]
                return envelope({"items": items, "total": len(items)})
            if path.startswith("/api/token/") and path.endswith("/key"):
                token_id = int(path.split("/")[3])
                owner = next(item for item in callers if user_ids[item.alias] == tokens[token_id]["user_id"])
                return envelope({"key": credentials[owner.alias]["acuToken"][3:]})
            if path == "/v1/models":
                return ((401, {}) if caller.alias in deleted else (200, {"data": [{"id": model} for model in acceptance["MODELS"]]}))
            if path.startswith("/api/token/"):
                token_id = int(path.rsplit("/", 1)[1])
                token = tokens[token_id]
                owner = next(item for item in callers if user_ids[item.alias] == token["user_id"])
                if method == "DELETE":
                    deleted.add(owner.alias)
                    token["status"] = 0
                    return envelope(None)
                return envelope({**token, "expired_time": int(time.time()) + 600,
                                 "remain_quota": token_balances[owner.alias], "unlimited_quota": False,
                                 "model_limits_enabled": True, "model_limits": ",".join(acceptance["MODELS"])})
            if path.startswith("/api/log/self?"):
                request_id = parse_qs(urlsplit(path).query)["request_id"][0]
                row = consumed[request_id]
                items = [row] if row["user_id"] == user_ids[caller.alias] else []
                return envelope({"total": len(items), "items": items})
            pytest.fail("unexpected Console fixture route")
        return real_http(origin, method, path, headers, body)

    def on_receipt(owner, key, kind):
        if owner in deleted or ambiguous:
            return {"state": "unknown", "result_available": False}
        request_id = "acu-mem-" + key
        if kind != "embedding" and request_id not in pending:
            pending.add(request_id)
            return {"request_id": request_id, "state": "pending", "result_available": False}
        if request_id not in consumed:
            caller = next(item for item in callers if item.alias == owner)
            chat = kind != "embedding"
            other = ({"acu_billing_status": "finalized", "user_charge_cny": "0.00007", "cached_input_tokens": 1,
                      "acu_cost_breakdown": {"retail_fx_cny_per_usd": "7", "retail_reference_amount_cny": "0.00007",
                                             "retail_model_multiplier": "1", "retail_price_version": "fixture",
                                             "retail_cache_creation_input_tokens": "0", "retail_input_accounting_mode": "includes_cached",
                                             "retail_reference_currency": "USD", "retail_reference_prices": {
                                                 "inputPricePerMillion": 2, "outputPricePerMillion": 5, "cachedInputPricePerMillion": 1}}}
                     if chat else {"actual_model": acceptance["EMBEDDING"], "model_ratio": 0.005, "group_ratio": 1})
            charge = 5 if chat else 1
            consumed[request_id] = {"request_id": request_id, "user_id": user_ids[owner], "token_id": caller.token_id,
                                    "group": "default", "type": 2, "quota": charge, "prompt_tokens": 3,
                                    "completion_tokens": 1 if chat else 0,
                                    "model_name": acceptance["CHAT"] if chat else acceptance["EMBEDDING"],
                                    "other": json.dumps(other | {"source": "acu-mem", "billing_source": "wallet"})}
            account_balances[owner] -= charge
            token_balances[owner] -= charge
            caller_token = tokens[caller.token_id]
            caller_token["used_quota"] += charge
            caller_token["remain_quota"] -= charge
        return {"request_id": request_id, "state": "completed", "result_available": False}

    with pytest.MonkeyPatch.context() as patch, ExitStack() as stack:
        patch.setitem(acceptance["run"].__globals__, "http", fixture_http)
        patch.setitem(acceptance["run"].__globals__, "require_token_drain", gate)
        relay_url = stack.enter_context(run_relay(credentials, calls, service_key,
                                     facts=acceptance["FACTS"], chat_model=acceptance["CHAT"],
                                     embedding_model=acceptance["EMBEDDING"], on_receipt=on_receipt))
        listener = stack.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        plugmem = f"http://127.0.0.1:{listener.getsockname()[1]}"
        environment = {
            "PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT), "CHROMA_MODE": "persistent",
            "CHROMA_PATH": str(tmp_path / "chroma"), "ANONYMIZED_TELEMETRY": "False",
            "PLUGMEM_INFERENCE_MODE": "acu", "PLUGMEM_ACU_STATE_PATH": str(tmp_path / "ledger.sqlite3"),
            "PLUGMEM_ACU_TENANT_KEYS": json.dumps({item.alias.lower(): item.tenant_key for item in callers}),
            "ACU_NEW_API_BASE_URL": relay_url, "ACU_MEM_SERVICE_KEY": service_key,
            "ACU_LLM_MODEL": acceptance["CHAT"], "ACU_EMBEDDING_MODEL": acceptance["EMBEDDING"],
        }
        service = stack.enter_context(ExitStack())
        processes.append(service.enter_context(run_plugmem(listener, plugmem, environment, tmp_path)))

        def restart():
            service.close()
            processes.append(service.enter_context(run_plugmem(listener, plugmem, environment, tmp_path)))

        with (tmp_path / "audit.jsonl").open("w+") as audit:
            args = (console, plugmem, callers, restart, audit, "fixture", Decimal(7), prior, Decimal("2.50"),
                    tmp_path / "router-drain.py")
            if ambiguous or blocked:
                with pytest.raises(acceptance["AcceptanceError"], match="ambiguous" if ambiguous else "Token drain"):
                    acceptance["run"](*args)
            else:
                acceptance["run"](*args)
            audit.seek(0)
            raw = audit.read()
    assert all(caller.tenant_key not in raw and caller.dashboard not in raw and caller.bearer not in raw for caller in callers)
    events = [json.loads(line) for line in raw.splitlines()]
    assert {event["cap_cny"] for event in events if event["stage"] == "token_reserved"} == {"2.39", "2.38"}
    assert len(tokens) == 2 and {token["user_id"] for token in tokens.values()} == set(user_ids.values())
    assert all(token["expired_time"] > time.time() + 3_500 for token in tokens.values())
    assert gate_reads == ([] if ambiguous else ["A", "B"])
    if ambiguous:
        assert [event.get("state") for event in events if event["stage"] == "receipt"] == ["unknown"]
        assert {owner for owner, _ in calls} == {"A"}
        assert len(processes) == 1 and not deleted
    elif blocked:
        assert not deleted
    else:
        assert len(set(processes)) == 2 and deleted == {"A", "B"}
        assert len(calls) == len(consumed)
        assert {event["model"] for event in events if event["stage"] == "accounted"} == acceptance["MODELS"]
        assert {event["fact"] for event in events if event["stage"] == "recalled"} == set(acceptance["FACTS"].values())
