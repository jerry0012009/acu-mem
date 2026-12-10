import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createLifecycle, diskLifecycleStore, type LifecycleEvent, type LifecycleOptions, type LifecycleSession } from "../src/index.js";

const config = { baseUrl: "http://127.0.0.1:19119", apiKey: "legacy-credential", timeoutMs: 200 };
const caller = { tenantKey: "t".repeat(32), acuToken: `sk-${"a".repeat(48)}` };
const billing = { mode: "acu", caller } as const;
const request = "Please change the default setting for this repository.";
const correction = "Use blue";

type Call = { endpoint: string; bytes: string; operationId: string | null; headers: Headers };

describe("managed root task lifecycle with caller credentials", () => {
  let root: string;
  let session: LifecycleSession;
  let calls: Call[];
  let fail: Set<string>;
  const respond = (body: unknown) => new Response(JSON.stringify(body));

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "plugmem-lifecycle-"));
    session = { harness: "custom", sessionId: "session", cwd: root };
    calls = [];
    fail = new Set();
    vi.stubGlobal("fetch", vi.fn(async (url: URL, options: RequestInit) => {
      const headers = new Headers(options.headers);
      expect(headers.get("Authorization")).toBe(`Bearer ${caller.acuToken}`);
      expect(headers.get("X-API-Key")).toBe(caller.tenantKey);
      if (options.method === "GET") return respond({ stats: { semantic: 1 } });
      const endpoint = url.pathname.split("/").at(-1)!;
      const operationId = headers.get("Idempotency-Key");
      expect(operationId).toMatch(/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/);
      calls.push({ endpoint, operationId, headers, bytes: String(options.body) });
      if (fail.delete(endpoint)) throw new Error("fixture interrupted connection after request receipt");
      if (endpoint === "retrieve") return respond({ variables: { semantic_memory: "Preferred color: blue" } });
      if (endpoint === "extract") return respond({ memories: [{ type: "semantic", semantic_memory: "blue", tags: [caller.tenantKey], source: "correction", confidence: 0.9 }] });
      return respond({ status: "ok" });
    }));
  });

  afterEach(async () => {
    vi.unstubAllGlobals();
    await rm(root, { recursive: true, force: true });
  });

  function client(opts?: Partial<LifecycleOptions>) {
    return createLifecycle({
      config, billing,
      state: (scope, payment) => diskLifecycleStore(config, scope, payment, join(root, "state")),
      ...opts,
    });
  }

  function prompt(id: string, source: "human" | "history" | "tool" | "agent", text = request): LifecycleEvent {
    return { type: "prompt", taskId: "task", id, source, text };
  }

  it("ignores non-human inputs, deduplicates by ID, and uses 30 JS characters", async () => {
    const lifecycle = client();
    for (const source of ["history", "tool", "agent"] as const) {
      expect(await lifecycle.handle(session, prompt(`${source}-different-id`, source))).toBeNull();
    }
    expect(await lifecycle.handle(session, prompt("", "human"))).toBeNull();
    expect(await lifecycle.handle(session, prompt("short", "human", "😀".repeat(14) + "x"))).toBeNull();
    expect(await lifecycle.handle(session, prompt("exact", "human", "😀".repeat(15)))).not.toBeNull();
    const same = prompt("fresh", "human");
    const invoked = await Promise.all([lifecycle.handle(session, same), client().handle(session, same)]);
    expect(invoked.filter(Boolean)).toHaveLength(1);
    expect(await lifecycle.handle(session, prompt("fresh-same-text", "human"))).not.toBeNull();
    expect(calls.map(({ endpoint }) => endpoint)).toEqual(["retrieve", "retrieve", "retrieve"]);
    expect(new Set(calls.map(({ operationId }) => operationId)).size).toBe(3);
  });

  it("keeps a short correction and prior evidence across compact; processes only delta at delivery", async () => {
    const lifecycle = client();
    const handle = (event: Omit<Extract<LifecycleEvent, { type: "tool" }>, "taskId"> | { type: "preCompact" | "postCompact" | "delivery" | "assistant"; id: string; text?: string }) =>
      lifecycle.handle(session, { taskId: "task", ...event } as LifecycleEvent);
    await lifecycle.handle(session, prompt("request", "human"));
    await handle({ type: "tool", id: "first-try", name: "Write", input: { color: "red" }, output: "configured red", outcome: "success" });
    await lifecycle.handle(session, prompt("short-correction", "human", correction));
    await handle({ type: "assistant", id: "progress", text: "I will fix this." });
    expect(calls.map(({ endpoint }) => endpoint)).toEqual(["retrieve"]);
    await handle({ type: "preCompact", id: "compact" });
    await handle({ type: "preCompact", id: "compact" });
    await handle({ type: "postCompact", id: "compact" });
    await handle({ type: "preCompact", id: "no-new-evidence" });
    await handle({ type: "tool", id: "second-try", name: "Write", input: { color: "blue", padding: caller.acuToken }, output: "configured blue", outcome: "success" });
    await handle({ type: "assistant", id: "final-text", text: "Verified blue with the test suite." });
    await handle({ type: "delivery", id: "delivered", text: "Verified blue with the test suite." });
    await handle({ type: "delivery", id: "delivered", text: "Repeated boundary" });
    await handle({ type: "delivery", id: "different-delivery-id", text: "Repeated boundary" });
    expect(calls.map(({ endpoint }) => endpoint)).toEqual(["retrieve", "extract", "memories", "extract", "memories"]);
    const windows = calls.filter(({ endpoint }) => endpoint === "extract").map(({ bytes }) => JSON.parse(bytes).candidates[0].window);
    expect(windows[0]).toContain(request);
    expect(windows[0]).toContain(correction);
    expect(windows[0]).not.toContain("Verified blue");
    const [prior, delta] = windows[1].split("New evidence since the last boundary");
    expect(prior).toContain(request);
    expect(prior).toContain(correction);
    expect(prior).toContain("configured red");
    expect(delta).not.toContain(correction);
    expect(delta).toContain("configured blue");
    expect(delta.match(/Verified blue with the test suite\./g)).toHaveLength(1);
    const [scope] = await readdir(join(root, "state"));
    const stored = await readFile(join(root, "state", scope, "lifecycle-v1.json"), "utf8");
    for (const secret of [caller.acuToken, caller.acuToken.slice(3), caller.tenantKey]) {
      expect(stored).not.toContain(secret);
      expect(calls.every(({ bytes }) => !bytes.includes(secret))).toBe(true);
    }
  });

  it("does not rebill or reinsert a compacted answer repeated at delivery", async () => {
    const lifecycle = client();
    const text = "Verified blue with the test suite.";
    await lifecycle.handle(session, prompt("feedback", "human", correction));
    await lifecycle.handle(session, { type: "assistant", taskId: "task", id: "answer", text });
    await lifecycle.handle(session, { type: "preCompact", taskId: "task", id: "compact" });
    await lifecycle.handle(session, { type: "delivery", taskId: "task", id: "delivered", text });
    expect(calls.map(({ endpoint }) => endpoint)).toEqual(["extract", "memories"]);
  });

  it("retries an interrupted operation byte-for-byte with a fresh client, without rerunning completed extraction", async () => {
    fail.add("retrieve");
    const user = prompt("request", "human");
    expect(await client().handle(session, user)).toBeNull();
    expect(await client().handle(session, prompt("different-id-history-replay", "history"))).toBeNull();
    expect(await client().handle(session, user)).not.toBeNull();
    const delivery: LifecycleEvent = { type: "delivery", taskId: "task", id: "finished", text: "Verified." };
    fail.add("extract");
    await client().handle(session, delivery);
    fail.add("memories");
    await client().handle(session, { ...delivery, text: "An unrelated changed payload" });
    await client().handle(session, delivery);
    await client().handle(session, delivery);
    expect(calls.map(({ endpoint }) => endpoint)).toEqual(["retrieve", "retrieve", "extract", "extract", "memories", "memories"]);
    for (const start of [0, 2, 4]) {
      expect(calls[start + 1]).toEqual(calls[start]);
    }
    expect(new Set(calls.map(({ operationId }) => operationId)).size).toBe(3);
  });

  it("does not fall back to legacy if one caller credential is absent", () => {
    expect(() => client({ billing: { mode: "acu", caller: { ...caller, acuToken: "" } } })).toThrow(/caller ACU Token/);
    expect(calls).toHaveLength(0);
  });
});
