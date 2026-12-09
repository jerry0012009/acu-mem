import { spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdir, open, readFile, rename, rm } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";

import type { CoreConfig } from "./config.js";
import type { LifecycleBilling, LifecycleSession, LifecycleStore } from "./lifecycle.js";

export function diskLifecycleStore(
  config: Pick<CoreConfig, "baseUrl" | "apiKey">,
  session: LifecycleSession,
  billing: LifecycleBilling,
  root = process.env.PLUGMEM_STATE_DIR ?? join(homedir(), ".cache", "plugmem", "sessions"),
  graphId?: string,
): LifecycleStore {
  const caller = billing.mode === "acu"
    ? [billing.caller.tenantKey, billing.caller.acuToken.replace(/^sk-/i, "")]
    : [config.apiKey];
  const scope = createHash("sha256").update(JSON.stringify([
    config.baseUrl.replace(/\/+$/, ""), billing.mode, caller, session.harness, session.sessionId,
    ...(graphId ? [graphId] : []),
  ])).digest("hex");
  const dir = join(root, scope);

  function file(key: string) {
    if (!/^[a-z0-9_-]+$/i.test(key)) throw new TypeError("Invalid lifecycle state key");
    return join(dir, `${key}.json`);
  }

  return {
    async exclusive(run) {
      await mkdir(dir, { recursive: true, mode: 0o700 });
      const lock = await open(join(dir, "lock"), "a", 0o600);
      try {
        await new Promise<void>((resolve, reject) => {
          const child = spawn("flock", ["-x", "-w", "25", "3"], { stdio: ["ignore", "ignore", "ignore", lock.fd] });
          child.on("error", reject);
          child.on("exit", (code) => code === 0 ? resolve() : reject(new Error("Lifecycle state lock unavailable")));
        });
        return await run();
      } finally {
        await lock.close();
      }
    },
    async get<T>(key: string) {
      try {
        return JSON.parse(await readFile(file(key), "utf8")) as T;
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
        return undefined;
      }
    },
    async set(key, value) {
      const target = file(key);
      const temporary = `${target}.${randomUUID()}.tmp`;
      try {
        const handle = await open(temporary, "wx", 0o600);
        try {
          await handle.writeFile(JSON.stringify(value));
          await handle.sync();
        } finally {
          await handle.close();
        }
        await rename(temporary, target);
        const directory = await open(dir, "r");
        try {
          await directory.sync();
        } finally {
          await directory.close();
        }
      } finally {
        await rm(temporary, { force: true });
      }
    },
    async del(key) {
      await rm(file(key), { force: true });
    },
  };
}
