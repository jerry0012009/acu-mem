import type { ResolvedCoreConfig } from "./config.js";
import {
  PlugMemConnectionError,
  PlugMemError,
  type ExtractRequest,
  type ExtractResponse,
  type GraphResponse,
  type GraphListResponse,
  type HealthResponse,
  type MemoryInsertRequest,
  type MemoryInsertResponse,
  type ReasonRequest,
  type ReasonResponse,
  type RetrieveRequest,
  type RetrieveResponse,
  type StatsResponse,
} from "./types.js";

const RETRYABLE_STATUS_CODES = new Set([408, 429, 502, 503, 504]);
const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

export interface ACUCallerCredentials {
  readonly tenantKey: string;
  readonly acuToken: string;
}

export interface ACUOperationCredentials extends ACUCallerCredentials {
  readonly operationId: string;
}

export interface ACUModelReceipt {
  readonly state: "unknown" | "pending" | "completed";
  readonly request_id?: string;
  readonly result_available: false;
}

function parseReceipt(value: unknown, caller: ACUCallerCredentials): ACUModelReceipt | undefined {
  if (typeof value !== "object" || value === null) return undefined;
  const { state, request_id } = value as Record<string, unknown>;
  if (state !== "unknown" && state !== "pending" && state !== "completed") return undefined;
  if (typeof request_id === "string" && /^acu-mem-[A-Za-z0-9_-]{1,100}$/.test(request_id) &&
      !request_id.includes(caller.acuToken.replace(/^sk-/i, "")) && !request_id.includes(caller.tenantKey)) {
    return { state, request_id, result_available: false };
  }
  return { state: "unknown", result_available: false };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class PlugMemClient {
  constructor(private readonly cfg: ResolvedCoreConfig) {}

  private async request<T>(
    method: string,
    path: string,
    body?: unknown,
    caller?: ACUCallerCredentials,
    operationId?: string,
  ): Promise<T> {
    if (caller !== undefined) return this.requestForCaller<T>(method, path, body, caller, operationId);

    const url = `${this.cfg.baseUrl}${path}`;
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: "application/json",
    };
    if (this.cfg.apiKey) headers["X-API-Key"] = this.cfg.apiKey;

    let lastError: unknown;

    for (let attempt = 0; attempt <= this.cfg.maxRetries; attempt++) {
      if (attempt > 0) await sleep(500 * 2 ** (attempt - 1));

      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.cfg.timeoutMs);

      try {
        const response = await fetch(url, {
          method,
          headers,
          body: body !== undefined ? JSON.stringify(body) : undefined,
          signal: controller.signal,
        });
        clearTimeout(timer);

        if (response.ok) {
          if (response.status === 204) return undefined as T;
          return (await response.json()) as T;
        }

        let errorBody: unknown;
        try {
          errorBody = await response.json();
        } catch {
          errorBody = await response.text().catch(() => null);
        }

        if (
          RETRYABLE_STATUS_CODES.has(response.status) &&
          attempt < this.cfg.maxRetries
        ) {
          lastError = new PlugMemError(
            `${method} ${path} failed with ${response.status}`,
            response.status,
            errorBody,
          );
          continue;
        }

        throw new PlugMemError(
          `${method} ${path} failed with ${response.status}`,
          response.status,
          errorBody,
        );
      } catch (err) {
        clearTimeout(timer);
        if (err instanceof PlugMemError) throw err;

        lastError = err;
        if (attempt < this.cfg.maxRetries) continue;

        throw new PlugMemConnectionError(
          `${method} ${path} failed after ${this.cfg.maxRetries + 1} attempts`,
          lastError,
        );
      }
    }

    throw new PlugMemConnectionError(
      `${method} ${path} failed after ${this.cfg.maxRetries + 1} attempts`,
      lastError,
    );
  }

  private async requestOperation<T>(path: string, body: unknown, caller?: ACUOperationCredentials): Promise<T> {
    if (caller !== undefined && !UUID_V4.test(caller?.operationId ?? "")) {
      throw new TypeError("An ACU operation ID must be a lowercase UUIDv4");
    }
    return this.request<T>("POST", path, body, caller, caller?.operationId);
  }

  private async requestForCaller<T>(
    method: string,
    path: string,
    body: unknown,
    caller: ACUCallerCredentials,
    operationId?: string,
  ): Promise<T> {
    if (
      !/^[A-Za-z0-9_-]{32,}$/.test(caller?.tenantKey ?? "") ||
      !/^(?:sk-)?[A-Za-z0-9]{48}$/.test(caller?.acuToken ?? "")
    ) {
      throw new TypeError("A tenant service key and caller ACU Token are required");
    }
    const url = new URL(`${this.cfg.baseUrl}${path}`);
    const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
    if (url.protocol !== "https:" && !(url.protocol === "http:" && loopback)) {
      throw new TypeError("ACU requests require HTTPS or loopback HTTP");
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.cfg.timeoutMs);
    try {
      const response = await fetch(url, {
        method,
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "X-API-Key": caller.tenantKey,
          Authorization: `Bearer ${caller.acuToken}`,
          ...(operationId !== undefined ? { "Idempotency-Key": operationId } : {}),
        },
        body: body === undefined ? undefined : JSON.stringify(body),
        redirect: "error",
        signal: controller.signal,
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => undefined) as {
          receipt?: unknown; step?: number; state?: unknown; step_count?: number;
        } | undefined;
        const receipt = parseReceipt(payload?.receipt, caller);
        const step = typeof payload?.step === "number" && Number.isSafeInteger(payload.step) && payload.step > 0
          ? payload.step : undefined;
        const unavailable = response.status === 409 && payload?.state === "operation_result_unavailable";
        const stepCount = typeof payload?.step_count === "number" && Number.isSafeInteger(payload.step_count) && payload.step_count >= 0
          ? payload.step_count : undefined;
        const uncertain = response.status === 408 || response.status >= 500;
        const detail = receipt?.state === "completed" ? " Settlement is confirmed. The result is unavailable."
          : unavailable ? " The operation was already reserved and its result is unavailable."
          : uncertain ? " Billing outcome may be unknown." : "";
        const recovery = receipt ? { receipt, step }
          : unavailable ? { state: "operation_result_unavailable", step_count: stepCount } : undefined;
        throw new PlugMemError(`PlugMem returned HTTP ${response.status} for an ACU request.${detail}`, response.status, recovery);
      }
      if (response.status === 204) return undefined as T;
      return (await response.json()) as T;
    } catch (err) {
      if (err instanceof PlugMemError) throw err;
      throw new PlugMemConnectionError("ACU request did not return a usable response. Billing outcome may be unknown.");
    } finally {
      clearTimeout(timer);
    }
  }

  async createGraph(graphId?: string, caller?: ACUCallerCredentials): Promise<GraphResponse> {
    return this.request<GraphResponse>("POST", "/api/v1/graphs", {
      graph_id: graphId,
    }, caller);
  }

  async getGraph(graphId: string, caller?: ACUCallerCredentials): Promise<GraphResponse> {
    return this.request<GraphResponse>(
      "GET",
      `/api/v1/graphs/${encodeURIComponent(graphId)}`,
      undefined,
      caller,
    );
  }

  async listGraphs(caller?: ACUCallerCredentials): Promise<GraphListResponse> {
    return this.request<GraphListResponse>("GET", "/api/v1/graphs", undefined, caller);
  }

  async deleteGraph(graphId: string, caller?: ACUCallerCredentials): Promise<void> {
    await this.request<void>(
      "DELETE",
      `/api/v1/graphs/${encodeURIComponent(graphId)}`,
      undefined,
      caller,
    );
  }

  // Idempotent: returns the graph if it exists, otherwise creates it.
  // Graph IDs derived from repo URLs may not exist on first session;
  // core uses this on session_start.
  async ensureGraph(graphId: string, caller?: ACUCallerCredentials): Promise<GraphResponse> {
    try {
      return await this.getGraph(graphId, caller);
    } catch (err) {
      if (err instanceof PlugMemError && err.statusCode === 404) {
        return this.createGraph(graphId, caller);
      }
      throw err;
    }
  }

  async getStats(graphId: string, caller?: ACUCallerCredentials): Promise<StatsResponse> {
    return this.request<StatsResponse>(
      "GET",
      `/api/v1/graphs/${encodeURIComponent(graphId)}/stats`,
      undefined,
      caller,
    );
  }

  async insertMemories(
    graphId: string,
    request: MemoryInsertRequest,
    caller?: ACUOperationCredentials,
  ): Promise<MemoryInsertResponse> {
    return this.requestOperation<MemoryInsertResponse>(
      `/api/v1/graphs/${encodeURIComponent(graphId)}/memories`,
      request,
      caller,
    );
  }

  async retrieve(
    graphId: string,
    query: RetrieveRequest,
    caller?: ACUOperationCredentials,
  ): Promise<RetrieveResponse> {
    return this.requestOperation<RetrieveResponse>(
      `/api/v1/graphs/${encodeURIComponent(graphId)}/retrieve`,
      query,
      caller,
    );
  }

  async reason(
    graphId: string,
    query: ReasonRequest,
    caller?: ACUOperationCredentials,
  ): Promise<ReasonResponse> {
    return this.requestOperation<ReasonResponse>(
      `/api/v1/graphs/${encodeURIComponent(graphId)}/reason`,
      query,
      caller,
    );
  }

  async healthCheck(): Promise<HealthResponse> {
    return this.request<HealthResponse>("GET", "/health");
  }

  async extract(request: ExtractRequest, caller?: ACUOperationCredentials): Promise<ExtractResponse> {
    return this.requestOperation<ExtractResponse>(
      "/api/v1/extract",
      request,
      caller,
    );
  }

  async getACUModelReceipt(caller: ACUOperationCredentials, step: number): Promise<ACUModelReceipt> {
    if (!UUID_V4.test(caller.operationId) || !Number.isSafeInteger(step) || step < 1 || step > 999_999_999) {
      throw new TypeError("A valid ACU operation ID and model step are required");
    }
    const result = await this.request<unknown>(
      "GET", `/api/v1/acu/operations/${caller.operationId}/steps/${step}`, undefined, caller,
    );
    return parseReceipt(result, caller) ?? { state: "unknown", result_available: false };
  }
}
