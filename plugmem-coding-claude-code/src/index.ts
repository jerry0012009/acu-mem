export { runHook } from "./bin/cc-hook.js";
export {
  toSessionStart,
  toUserPrompt,
  toPreTool,
  toPostTool,
  toPreCompact,
  toSessionEnd,
  type CCStdinPayload,
} from "./normalize.js";
export { injectionToStdout } from "./respond.js";
export { handleClientEvent, handleNativeHook, type ClientInput } from "./lifecycle.js";
