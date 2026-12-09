import { afterEach, describe, expect, it, vi } from "vitest";
import { PlugMemClient, type ACUCallerCredentials } from "../src/client.js";
import { resolveConfig } from "../src/config.js";

const first = { tenantKey: "first-key-".repeat(4), acuToken: `sk-${"A".repeat(48)}`, operationId: "12345678-1234-4000-8000-123456789abc" };
const second = { tenantKey: "second-key-".repeat(4), acuToken: `sk-${"B".repeat(48)}`, operationId: "12345678-1234-4000-8000-123456789def" };
const baseUrl = "https://plugmem.invalid";

function makeClient(config = { baseUrl, apiKey: "legacy-service-key" }) {
  return new PlugMemClient(resolveConfig(config));
}

function credentialHeaders(caller: ACUCallerCredentials) {
  return { "X-API-Key": caller.tenantKey, Authorization: `Bearer ${caller.acuToken}` };
}

afterEach(() => vi.unstubAllGlobals());

describe("PlugMemClient", () => {
  it("keeps credentials scoped to concurrent calls and preserves legacy authentication", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => Response.json({ mode: "semantic_memory" }));
    vi.stubGlobal("fetch", fetchMock);
    const client = makeClient();
    const supplied = { ...first, source: "forged", userId: "forged", routingPolicy: "forged" };
    await Promise.all([
      client.retrieve("first/graph", { observation: "first" }, supplied),
      client.retrieve("second/graph", { observation: "second" }, second),
    ]);
    await client.listGraphs();

    expect(String(fetchMock.mock.calls[0][0])).toBe(`${baseUrl}/api/v1/graphs/first%2Fgraph/retrieve`);
    expect(fetchMock.mock.calls[0][1].headers).toEqual({
      Accept: "application/json", "Content-Type": "application/json", ...credentialHeaders(first),
      "Idempotency-Key": first.operationId,
    });
    expect(fetchMock.mock.calls[1][1].headers).toMatchObject(credentialHeaders(second));
    expect(fetchMock.mock.calls[0][1].body).toBe(JSON.stringify({ observation: "first" }));
    expect(fetchMock.mock.calls[2][1].headers).toMatchObject({ "X-API-Key": "legacy-service-key" });
    expect(fetchMock.mock.calls[2][1].headers).not.toHaveProperty("Authorization");
  });

  it("uses the same credentials to look up and create a missing graph", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(null, { status: 404 }))
      .mockResolvedValueOnce(Response.json({ graph_id: "new" }, { status: 201 }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(makeClient().ensureGraph("new", first)).resolves.toEqual({ graph_id: "new" });
    expect(fetchMock.mock.calls.map(([, request]) => request.method)).toEqual(["GET", "POST"]);
    expect(fetchMock.mock.calls.map(([, request]) => request.headers)).toEqual([
      expect.objectContaining(credentialHeaders(first)),
      expect.objectContaining(credentialHeaders(first)),
    ]);
  });

  it("rejects incomplete credentials and remote cleartext before sending", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    await expect(makeClient().listGraphs({ ...first, acuToken: "" })).rejects.toThrow("caller ACU Token");
    await expect(makeClient({ baseUrl: "http://plugmem.invalid", apiKey: "legacy" }).listGraphs(first))
      .rejects.toThrow("require HTTPS");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("does not replay ambiguous ACU HTTP failures or expose their bodies", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(first.acuToken, { status: 502 }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(makeClient().extract({ candidates: [] }, first)).rejects.toMatchObject({
      statusCode: 502,
      message: expect.stringContaining("Billing outcome may be unknown"),
      body: undefined,
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][1].redirect).toBe("error");
  });

  it("does not replay or expose the cause of an ACU connection or redirect failure", async () => {
    const fetchMock = vi.fn().mockRejectedValue(new Error(first.acuToken));
    vi.stubGlobal("fetch", fetchMock);

    await expect(makeClient().retrieve("graph", { observation: "question" }, first)).rejects.toMatchObject({
      name: "PlugMemConnectionError",
      message: expect.stringContaining("Billing outcome may be unknown"),
      cause: undefined,
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("exposes scoped receipt fields and leaves a charged call without a result explicit", async () => {
    const receipt = { state: "completed", request_id: "acu-mem-fixture", result_available: false };
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ step: 1, receipt, detail: first.acuToken }, { status: 502 }))
      .mockResolvedValueOnce(Response.json({ ...receipt, sensitive: first.acuToken }));
    vi.stubGlobal("fetch", fetchMock);
    const client = makeClient();
    await expect(client.extract({ candidates: [] }, first)).rejects.toMatchObject({
      message: expect.stringContaining("Settlement is confirmed"),
      body: { step: 1, receipt },
    });
    await expect(client.getACUModelReceipt(first, 1)).resolves.toEqual(receipt);
    expect(String(fetchMock.mock.calls[1][0])).toBe(`${baseUrl}/api/v1/acu/operations/${first.operationId}/steps/1`);
    expect(fetchMock.mock.calls[1][1].method).toBe("GET");
  });
});
