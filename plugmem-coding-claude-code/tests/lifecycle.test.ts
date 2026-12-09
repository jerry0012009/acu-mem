import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";

import { handleClientEvent, handleNativeHook } from "../src/lifecycle.js";

const DISK_TEST_TIMEOUT = 15_000;

it("checkpoints two compactions within one Codex turn without repeating either request", async () => {
  const workspace = await mkdtemp(join(tmpdir(), "plugmem-codex-compaction-"));
  const env = {
    PLUGMEM_BASE_URL: "http://127.0.0.1:12345",
    PLUGMEM_ACU_TOKEN: "a".repeat(48),
    PLUGMEM_TENANT_KEY: "t".repeat(32),
    PLUGMEM_STATE_DIR: join(workspace, "state"),
  };
  const fetchMock = vi.fn(async (_url: string, options: RequestInit) => {
    expect(typeof options.body).toBe("string");
    return Response.json({ memories: [] });
  });
  vi.stubGlobal("fetch", fetchMock);
  const session = { session_id: "thread", cwd: workspace, turn_id: "same-turn" };
  const prompt = async (id: string, text: string) => {
    await handleClientEvent("codex", {
      sessionId: session.session_id,
      cwd: workspace,
      event: { type: "prompt", id, taskId: "task", source: "human", text },
    }, true, env);
    await handleNativeHook("codex", { ...session, hook_event_name: "UserPromptSubmit", prompt: text }, env);
  };
  const compact = async (hook: "PreCompact" | "PostCompact") =>
    handleNativeHook("codex", { ...session, hook_event_name: hook }, env);

  try {
    await prompt("original", "Install dependencies");
    await handleNativeHook("codex", { ...session, hook_event_name: "Stop", last_assistant_message: "Tried npm." }, env);
    await compact("PreCompact");
    await compact("PreCompact");
    await compact("PostCompact");
    await compact("PostCompact");

    await prompt("correction", "Use pnpm");
    await handleNativeHook("codex", { ...session, hook_event_name: "Stop", last_assistant_message: "Verified pnpm." }, env);
    await compact("PreCompact");
    await compact("PreCompact");
    await compact("PostCompact");

    expect(fetchMock).toHaveBeenCalledTimes(2);
    const windows = fetchMock.mock.calls.map(([, options]) => JSON.parse(String(options.body)).candidates[0].window);
    expect(windows[0]).toContain('assistant: "Tried npm."');
    const incremental = windows[1].split("New evidence since the last boundary")[1];
    expect(incremental).toContain('user: "Use pnpm"');
    expect(incremental).toContain('assistant: "Verified pnpm."');
    expect(incremental).not.toContain("Tried npm.");
  } finally {
    vi.unstubAllGlobals();
    await rm(workspace, { recursive: true, force: true });
  }
}, DISK_TEST_TIMEOUT);
