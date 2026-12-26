# Router promotion learning

The private Router `memories` and `idle/memories` routes accept
`{"mode":"promotion","session_id":"…","candidates":[{"kind":"correction","window":"…"}]}`.
At compact or after six hours of inactivity, Router builds a single task window
from normalized events. Already claimed evidence is context only, even while
waiting for its receipt, so late completion cannot change an idle grant's digest.
Only unclaimed events are new evidence. Each line quotes a user or assistant
message, a tool call or result, or a plan transition. A user role is not proof
of authorship. The same extraction call rejects auxiliary prompts and evaluates
new feedback and verified repairs without an English keyword gate. Larger
windows remain subject to transport and model limits, not a 4096-character slice.

PlugMem extracts and inserts semantic and procedural memories within the same
account-bound operation. It embeds on the target graph's backend and checkpoints
the result under the original operation ID. Empty candidates skip inference and
local writer admission. Empty extraction results skip embeddings, graph creation
and insertion. Both empty results receive a completed receipt. The general
`/extract` and graph memory APIs retain their contracts.

## Reading the lifecycle logs

Each authenticated Router attempt logs `status`, `outcome` and `elapsed_ms`
without transcript, memory, model output or credentials. Count fresh operations
separately from `duplicate` (cached response), `reserved` (no result yet),
`conflict` and `gate_rejected`. Replays do not repeat write or selection counts.

- `acu_mem_promotion` distinguishes `idle` from `compact`, counts candidates,
  validated extractions and new semantic/procedural nodes. `no_candidates`
  means no model call; `empty_decision` means a valid empty array, not a
  parsing error or a known reason for the model's choice. `invalid_output`,
  `inference_failed` and `write_failed` are not successful skips. A failed
  write does not establish whether storage was partially updated.
- `acu_mem_recall` reports live and history selections separately. `hit` and
  `injection_ready=1` mean non-placeholder content was available to Router.
  `miss` and `no_graph` distinguish an empty result from an absent graph.
  Only Router can confirm whether it injected the returned content.

## Cutover

Upgrade PlugMem before Router. Existing short promotion candidates remain valid.
For pending idle grants, Router can reconstruct the previous candidate format
only when the new body does not match. The operation ID and original digest
must match before dispatch. A mismatch cancels the job without inference.
Rollback Router first; old Router cannot dispatch newly authorized window bodies.

Before switching, identify pending old jobs by operation ID, owning Token and
time. Scope any early cancellation to the authorized synthetic jobs. Check for
unfinished compact operations and claimed idle jobs on both Router slots, and
allow any accepted PlugMem operation to finish. Coordinate the standalone
PlugMem code switch with the canonical Router blue/green release. Roll back the
two releases together if needed. Preserve the ledger and the graph and use
receipts to reconcile ambiguous operations.
