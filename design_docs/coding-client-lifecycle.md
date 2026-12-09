# Coding client lifecycle

`createLifecycle` from `@plugmem/coding-core` uses client-owned human submissions and root-task completion. The Claude Code plugin and Codex hook entry point reuse this core. Existing `createCore` callers and Claude Code installations using only `PLUGMEM_API_KEY` retain their legacy behavior. Set `PLUGMEM_LIFECYCLE_MODE=managed` to use the new lifecycle with a legacy service.

## Caller and state

For ACU, supply `PLUGMEM_ACU_TOKEN` and `PLUGMEM_TENANT_KEY` to the trusted process invoking the adapter, or pass `{ mode: "acu", caller: { acuToken, tenantKey } }` when constructing the core. Either environment variable activates managed ACU mode and both are required. The adapter ignores claimed user IDs and credentials in event payloads. The service authenticates the bearer and tenant key. Inject credentials into trusted hook processes and exclude them from model-callable tool environments. A tool process running as the same OS user may still have access to those processes and their files, so isolate untrusted tools at the host boundary.

`diskLifecycleStore` supports Linux with `flock` and a local filesystem. It serializes access, atomically replaces the journal, and scopes it to the endpoint, harness session, and credential fingerprints. Raw configured credentials are omitted from records and redacted from evidence and extracted memory text. Set `PLUGMEM_STATE_DIR` for a dedicated state directory. Its files contain conversation evidence and pending request bodies. Keep the files for the session's replay window, including after client exit.

The adapter derives the graph from the repository by default. A trusted host can set `PLUGMEM_GRAPH_ID` to select a named graph and scope its journal to that graph. Each ACU retrieval, extraction, and insertion receives its own UUIDv4. A retry reuses the stored body, graph, and UUID after a crash. Extraction progress is saved before insertion so insertion can resume independently. If the service already reserved the operation but has no recoverable result, the adapter keeps it pending and does not issue a new UUID. Legacy services may execute a repeated write after an ambiguous failure because they lack the ACU operation contract.

## Client integration

Use an ID provided by the trusted UI or generated and saved by its controller at the moment of each new human submission. Preserve that ID on retries. Separate submissions can have identical text and different IDs. Share the same stable `taskId` for the original request, interim feedback, tool actions, and final delivery. The application decides which turn completes a root task.

- For Claude Code or Codex, call `plugmem-cc-hook --prepare claude-code` or `plugmem-cc-hook --prepare codex` before submitting each new human prompt. Pass the JSON shape shown here. Set the Claude session ID at startup or use the Codex app-server thread ID. Preparation retrieves memory from the trusted submission and registers it for injection by the synchronous `UserPromptSubmit` hook. Submit the same text immediately through the harness and serialize submissions through this host. Internal tasks, replays, and transcript imports should never register a pending submission. If the host cannot serialize that handoff, can receive an internal submission with identical text during the handoff, or the harness transforms the text, call `--event` directly and inject the returned context through the client.
- Use the Claude plugin's [`hooks/hooks.json`](../plugmem-coding-claude-code/hooks/hooks.json) or register `plugmem-cc-hook --codex` for `UserPromptSubmit`, `PostToolUse`, `PreCompact`, `PostCompact`, and `Stop` in Codex and approve the command in `/hooks`. `Stop` supplies assistant evidence. The host reports `delivery` via `--event` when it confirms successful root-task completion. A short correction can stay in one root task across Claude SDK turns. In Codex app-server, keep the same task for `turn/steer` and use `turn/completed` status plus `item/completed` assistant content to confirm delivery. Hookless integrations should report completed tool items and call `preCompact` before requesting compaction.
- For custom Messages, OpenAI, or Gemini clients, call `plugmem-cc-hook --event custom` or invoke the shared core directly. Await the prompt callback and inject its returned `text` before sending a model request. Report tool inputs and outcomes via `tool` and relevant progress via `assistant`. Call `preCompact` before replacing or discarding context and `postCompact` after replacement, using a stable ID for each compaction. The root agent reports `delivery` with the final assistant text. Messages `message_stop`, OpenAI `response.completed` or `finish_reason`, and Gemini `finishReason` close a model response and can occur mid-task around tool calls.

```json
{
  "sessionId": "harness-session-id",
  "cwd": "/path/to/project",
  "event": {
    "type": "prompt",
    "id": "submission-id",
    "taskId": "root-task-id",
    "source": "human",
    "text": "Please implement the requested project convention."
  }
}
```

For `delivery` and `assistant`, provide `id`, `taskId`, and `text`. For `tool`, provide `id`, `taskId`, `name`, `input`, `output`, and optionally `outcome: "success"` or `"failure"`. Recall fires at the shared default threshold of 30 JavaScript UTF-16 code units after trim. Any nonempty human feedback can inform learning. Events with `source: "history"`, `"tool"`, or `"agent"` do not qualify even when assigned a fresh ID. Only `preCompact` and `delivery` enqueue extraction. At later boundaries the previous evidence can inform extraction, while only the new evidence is marked for processing.

## Verified behavior

- Claude Code 2.1.283 in streaming SDK CLI mode gave the same `prompt_id` in `UserPromptSubmit`, `PostToolUse`, and `Stop`. The current human input was absent from the transcript at `UserPromptSubmit`. Later, its transcript record had `promptSource: "sdk"` and `turnOrigin: "sdk"`. `PostToolUse` carried `tool_response`, and `Stop` carried `last_assistant_message`. Manual compaction produced `PreCompact`, `SessionStart` with `source: "compact"`, then `PostCompact` with `compact_summary`. Claude documents that internal inputs also fire `UserPromptSubmit`, so the integration requires a host that can vouch for origin. [Claude hooks reference](https://code.claude.com/docs/en/hooks)
- Codex 0.172.0 app-server gave `turn_id` in all five hooks. Bash results also carried `tool_use_id`, `tool_input`, and `tool_response`. `turn/steer` fired `UserPromptSubmit` again with the same `turn_id`. App-server emitted a separate `item/completed` user message ID for the steer. The host registers the submission before forwarding it for reliable recall before model calls. `Stop` preceded a successful `turn/completed`. Manual compaction gave `PreCompact` and `PostCompact` with a separate turn ID. The fixture approved only its local hook definitions using `hooks/list` and their reported hashes. [Codex hooks](https://developers.openai.com/codex/hooks) [Codex app-server](https://developers.openai.com/codex/app-server)
- `scripts/check-coding-hooks.py` runs the installed clients against loopback model and memory fixtures with no external network interfaces. Both clients exercise a real Bash tool call, short feedback, rework, compact, explicit delivery, and remembered text in the next outbound model request. The Codex run steers during the active turn, tests `SIGKILL` recovery and supports an automatic compact test with a controlled token threshold. Claude uses a second SDK turn for the correction and manual compact. Claude automatic compaction, interactive in-flight steering and internal wakeups, and real extraction quality remain outside these tests. The stock UIs need a wrapper or provider integration when they cannot supply prompt provenance and root-task completion.

```sh
npm ci --prefix plugmem-coding-core
npm ci --prefix plugmem-coding-claude-code
npm run build --prefix plugmem-coding-core
npm run build --prefix plugmem-coding-claude-code
unshare -n bash -c 'ip link set lo up && exec python3 scripts/check-coding-hooks.py claude'
unshare -n bash -c 'ip link set lo up && exec python3 scripts/check-coding-hooks.py codex'
unshare -n bash -c 'ip link set lo up && exec python3 scripts/check-coding-hooks.py codex --auto-compact'
```
