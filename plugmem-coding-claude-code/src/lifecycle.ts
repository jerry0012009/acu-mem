import { createHash } from "node:crypto";
import {
  createLifecycle, diskLifecycleStore,
  type ContextInjection, type Harness, type LifecycleBilling, type LifecycleEvent, type LifecycleSession,
} from "@plugmem/coding-core";

import { injectionToStdout } from "./respond.js";

type NativeHarness = "claude-code" | "codex";

interface NativeInput {
  session_id: string;
  cwd: string;
  hook_event_name: string;
  prompt_id?: string;
  turn_id?: string;
  agent_id?: string;
  prompt?: string;
  tool_name?: string;
  tool_use_id?: string;
  tool_input?: unknown;
  tool_response?: unknown;
  tool_result?: unknown;
  error?: string;
  last_assistant_message?: string;
}

interface Binding {
  taskId?: string;
  prompt?: { id: string; taskId: string; hash: string; injection: ContextInjection | null };
  turns: Record<string, string>;
  compactions?: Record<string, { sequence: number; completed: boolean }>;
}

export type ClientInput = { sessionId: string; cwd: string; event: LifecycleEvent };

export function isManagedMode(env = process.env): boolean {
  return env.PLUGMEM_LIFECYCLE_MODE === "managed" || env.PLUGMEM_ACU_TOKEN !== undefined || env.PLUGMEM_TENANT_KEY !== undefined;
}

function runtime(env: NodeJS.ProcessEnv) {
  const baseUrl = env.PLUGMEM_BASE_URL;
  if (!baseUrl) return undefined;
  const billing: LifecycleBilling = env.PLUGMEM_ACU_TOKEN !== undefined || env.PLUGMEM_TENANT_KEY !== undefined
    ? { mode: "acu", caller: { acuToken: env.PLUGMEM_ACU_TOKEN ?? "", tenantKey: env.PLUGMEM_TENANT_KEY ?? "" } }
    : { mode: "legacy" };
  const config = { baseUrl, apiKey: env.PLUGMEM_API_KEY, timeoutMs: Number(env.PLUGMEM_TIMEOUT_MS) || 8_000, maxRetries: 0 };
  const graphId = env.PLUGMEM_GRAPH_ID;
  if (graphId !== undefined && !/^[a-z0-9][a-z0-9_-]{1,61}[a-z0-9]$/.test(graphId)) {
    throw new TypeError("Invalid PlugMem graph ID");
  }
  const state = (session: LifecycleSession) => diskLifecycleStore(config, session, billing, env.PLUGMEM_STATE_DIR, graphId);
  const lifecycle = createLifecycle({
    billing, state,
    config,
    graphId: graphId === undefined ? undefined : () => graphId,
    log: env.PLUGMEM_DEBUG === "1" ? (message) => process.stderr.write(`[plugmem] ${message}\n`) : undefined,
  });
  return { lifecycle, state };
}

const key = "native-binding";
const identity = (text: string) => createHash("sha256").update(text).digest("hex");

export async function handleClientEvent(harness: Harness, input: ClientInput, arm = false, env = process.env) {
  const context = runtime(env);
  if (!context || !input?.sessionId || !input.cwd || !input.event) return null;
  const session = { harness, sessionId: input.sessionId, cwd: input.cwd };
  const event = input.event;
  if (typeof event.id !== "string" || !event.id.trim() || typeof event.taskId !== "string" || !event.taskId.trim()) return null;
  const normalized = { ...event, id: identity(event.id), taskId: identity(event.taskId) };
  if (!arm) return context.lifecycle.handle(session, normalized);
  if (event.type === "prompt" && event.source === "human" && typeof event.text === "string" && event.text.trim()) {
    const store = context.state(session);
    const injection = await context.lifecycle.handle(session, normalized);
    const hash = identity(event.text.trim());
    await store.exclusive(async () => {
      const binding: Binding = await store.get<Binding>(key) ?? { turns: {} };
      if (binding.prompt?.id === normalized.id && binding.prompt.hash !== hash) return;
      const previous = binding.prompt?.id === normalized.id ? binding.prompt.injection : null;
      binding.prompt = { id: normalized.id, taskId: normalized.taskId, hash, injection: injection ?? previous };
      await store.set(key, binding);
    });
  }
  return null;
}

export async function handleNativeHook(harness: NativeHarness, input: NativeInput, env = process.env): Promise<string | null> {
  if (!input?.session_id || !input.cwd || input.agent_id) return null;
  const hook = input.hook_event_name;
  const turn = harness === "codex" ? input.turn_id : input.prompt_id;
  if (!turn || !["UserPromptSubmit", "PostToolUse", "PostToolUseFailure", "PreCompact", "PostCompact", "Stop"].includes(hook)) return null;
  const context = runtime(env);
  if (!context) return null;
  const session = { harness, sessionId: input.session_id, cwd: input.cwd };
  const store = context.state(session);
  const nativeTurn = identity(turn);
  if (hook === "UserPromptSubmit") {
    const prompt = input.prompt;
    if (typeof prompt !== "string") return null;
    const injection = await store.exclusive(async () => {
      const binding = await store.get<Binding>(key);
      if (binding?.prompt?.hash !== identity(prompt.trim())) return null;
      const { injection } = binding.prompt;
      binding.taskId = binding.prompt.taskId;
      binding.turns[nativeTurn] = binding.prompt.taskId;
      delete binding.prompt;
      await store.set(key, binding);
      return injection;
    });
    return injectionToStdout(hook, injection);
  }
  const target = await store.exclusive(async () => {
    const binding = await store.get<Binding>(key);
    const compactHook = hook === "PreCompact" || hook === "PostCompact";
    const taskId = binding?.turns[nativeTurn] ?? (compactHook ? binding?.taskId : undefined);
    if (!binding || !taskId) return null;
    if (!compactHook) return { taskId, id: nativeTurn };

    const compactions = binding.compactions ??= {};
    const previous = compactions[nativeTurn];
    if (hook === "PostCompact" && !previous) return null;
    const sequence = hook === "PreCompact" && previous?.completed
      ? previous.sequence + 1
      : previous?.sequence ?? 1;
    compactions[nativeTurn] = { sequence, completed: hook === "PostCompact" };
    await store.set(key, binding);
    return { taskId, id: `${nativeTurn}:${sequence}` };
  });
  if (!target) return null;
  const { id, taskId } = target;
  let event: LifecycleEvent | undefined;
  if (hook === "PreCompact" || hook === "PostCompact") {
    event = { type: hook === "PreCompact" ? "preCompact" : "postCompact", id, taskId };
  } else if (hook === "Stop" && input.last_assistant_message) {
    event = { type: "assistant", id: `${nativeTurn}:${identity(input.last_assistant_message)}`, taskId, text: input.last_assistant_message };
  } else if (input.tool_use_id && input.tool_name) {
    let toolInput = input.tool_input;
    let toolOutput = input.tool_response ?? input.tool_result ?? input.error;
    if (harness === "claude-code" && input.tool_name === "Bash" && hook === "PostToolUse") {
      if (toolInput && typeof toolInput === "object" && "command" in toolInput && typeof toolInput.command === "string") {
        toolInput = toolInput.command;
      }
      if (toolOutput && typeof toolOutput === "object" && "stdout" in toolOutput && typeof toolOutput.stdout === "string"
        && "stderr" in toolOutput && typeof toolOutput.stderr === "string") {
        toolOutput = [toolOutput.stdout, toolOutput.stderr].filter(Boolean).join("\n");
      }
    }
    event = { type: "tool", id: identity(input.tool_use_id), taskId, name: input.tool_name, input: toolInput,
      output: toolOutput,
      outcome: hook === "PostToolUseFailure" ? "failure" : harness === "claude-code" ? "success" : undefined };
  }
  if (event) await context.lifecycle.handle(session, event);
  return null;
}
