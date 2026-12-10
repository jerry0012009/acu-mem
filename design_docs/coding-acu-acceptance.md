# ACU coding client acceptance

Run `scripts/run-coding-acceptance.py` once per approved account after the coding packages are built. Select the assigned client with `--harness claude-code` or `--harness codex`. The driver uses a disposable workspace and fresh graph for each run. It writes an initial value, sends a short durable correction, verifies the rework, compacts the session, reports the root delivery, and waits for a coordinator-managed PlugMem restart before checking recall in a fresh session. Codex receives the correction through `turn/steer`. Claude receives it as a second SDK turn in the same root task.

## Routing and credentials

- `--ordinary-origin` is the HTTPS Console ACU relay origin serving `/v1/messages` or `/v1/responses`. `--model` is the approved ordinary model that the caller's Token can access over that protocol. The driver preserves ordinary ACU routing and account settings, including the user's Private ACU configuration.
- `--plugmem-origin` is the separately configured PlugMem API origin running `PLUGMEM_INFERENCE_MODE=acu`. On the PlugMem host use `http://127.0.0.1:18762`. For live HTTP the driver requires the literal IPv4 host `127.0.0.1` and permits it only for PlugMem. The driver sends the caller's Token and tenant key to that origin. PlugMem's authenticated `/internal/services/acu-mem/v1` upstream route disables Private Observer, Advisor, Learning, and the routing Judge on memory inference. The driver relies on this service configuration. [Caller billing and routing contract](acu-caller-billing.md)
- `--credentials-fd` takes an already-open descriptor numbered 3 or higher. `--credentials-file` opens an owner-only regular file without following symlinks. Supply one JSON object with `ordinary_token`, `memory_token`, and `tenant_key`. Put the same dedicated acceptance Token for the named account in both Token fields. Supply the acceptance tenant key assigned to that account. The account flag sets the label in the evidence. The coordinator verifies actual Token ownership separately.

The host reads and closes the credential descriptor before starting either CLI. A loopback relay supplies the real credentials only in outbound authentication headers. The CLI, hook process, and tool see short-lived local placeholders. The host uses a new client home, suppresses raw client logs, discards local state when the run ends, and drops upstream error bodies and arbitrary response headers. The loopback relay connects directly to the configured origins without following redirects. Use a trusted Linux host and protect the input file, restart pipe, and acceptance workspace from other same-account processes. The coordinator supplies account labels, Tokens, tenant keys, and approved ordinary model names at runtime; the public repository contains no private account identifiers.

## Running and reconciling

Build the packages with `npm run build --prefix plugmem-coding-core` followed by `npm run build --prefix plugmem-coding-claude-code`. Run once per account with the coordinator's approved endpoints, models, and request caps. Give each run its own private restart pipe. The examples use a FIFO per run. Open its write end in the supervising process during startup so the driver's read-side redirection can finish opening, and keep the writer open through the handshake.

```sh
umask 077
python3 scripts/run-coding-acceptance.py --live \
  --account "$approved_claude_account" --harness claude-code --model "$approved_claude_model" \
  --ordinary-origin "$approved_acu_origin" --plugmem-origin http://127.0.0.1:18762 \
  --max-model-posts "$approved_claude_request_cap" --credentials-fd 3 \
  --restart-fd 4 --restart-timeout-seconds 180 \
  3< "$claude_credential_file" 4< "$claude_restart_fifo" > claude-acceptance.jsonl

python3 scripts/run-coding-acceptance.py --live \
  --account "$approved_codex_account" --harness codex --model "$approved_codex_model" \
  --ordinary-origin "$approved_acu_origin" --plugmem-origin http://127.0.0.1:18762 \
  --max-model-posts "$approved_codex_request_cap" --credentials-fd 3 \
  --restart-fd 4 --restart-timeout-seconds 180 \
  3< "$codex_credential_file" 4< "$codex_restart_fifo" > codex-acceptance.jsonl
```

Wait for the flushed `restart_ready` event for the run ID. It means learning succeeded and the learning session has exited. Restart only PlugMem and confirm its `GET /api/v1/health` reports `status: ok` and that `llm_available`, `embedding_available`, and `chroma_available` are all `true`. Then write exactly `resume` followed by a newline to the matching run's pipe. The driver independently checks the same endpoint without credentials before emitting `restart_health_verified` and starting the fresh session. The confirmation deadline starts at `restart_ready` and defaults to 180 seconds with a configurable range of 1 to 900 seconds. A timeout, closed pipe, invalid confirmation, or unhealthy response ends the run before recall.

`--max-model-posts` counts ordinary model HTTP attempts, including compact and any token-count requests. The coordinator enforces and reconciles wallet quotas and the approved spending cap using approved Tokens and billing data. The driver emits JSON Lines with the account, run and session IDs, graph ID, phase, HTTP status, ordinary request correlation headers such as `X-Oneapi-Request-Id`, and memory operation UUIDs. Use the ordinary request ID in the Console consumption ledger. For memory charges, look up `/api/v1/acu/operations/{operation_id}/steps/{step}` using that caller's memory credentials, then reconcile the returned request ID in the ledger. Keep the records on a failed run as well. The run creates its named graph on PlugMem and leaves it available for reconciliation.

`fresh_session_recall.identifier` contains the scalar `blue-…` identifier from the fresh CLI's answer after the driver verifies that memory was injected and the answer exactly matches the correction. The evidence contains no raw model or health response.

## No-cost validation

```sh
unshare -n bash -c 'ip link set lo up && exec python3 -m unittest discover -s scripts -p test_coding_acceptance.py -v'
```

The tests launch the driver in `--fixture` mode with loopback ACU and PlugMem endpoints, a shared synthetic Token, and the real CLI versions. They exercise credential input by FD, session and operation correlation, real tool execution, steer and compact, root delivery retries, a mock PlugMem restart, and injection in a fresh session. They check that invalid confirmations, expired deadlines, redirects and unhealthy responses stop the driver at the restart barrier. The mock gateways supply model output and memory results. The coordinator verifies live routing, billing, extraction and restart persistence.
