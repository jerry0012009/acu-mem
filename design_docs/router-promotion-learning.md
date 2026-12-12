# Router promotion learning

The private Router `memories` and `idle/memories` routes accept
`{"mode":"promotion","session_id":"…","candidates":[{"kind":"correction","window":"…"}]}`.
Router submits the native PlugMem correction and failure-delta windows from its
claimed events. It passes the recorded timestamps and tool call IDs to the
pinned TypeScript detector. The detector ignores unknown tool outcomes and its
correction patterns are English. Ordinary turns can produce an empty list.

PlugMem extracts and inserts semantic and procedural memories within the same
account-bound operation. It embeds on the target graph's backend and checkpoints
the result under the original operation ID. Empty candidates skip inference and
local writer admission. Empty extraction results skip embeddings, graph creation
and insertion. Both empty results receive a completed receipt. The general
`/extract` and graph memory APIs retain their contracts.

## Cutover

The old private trajectory body receives HTTP 422. The idle grant binds the raw
body, so jobs armed under the old contract cannot dispatch using the new body.
Router's existing payload digest check cancels those jobs when it considers
them for dispatch. An original completed receipt remains available by GET.

Before switching, identify pending old jobs by operation ID, owning Token and
time. Scope any early cancellation to the authorized synthetic jobs. Check for
unfinished compact operations and claimed idle jobs on both Router slots, and
allow any accepted PlugMem operation to finish. Coordinate the standalone
PlugMem code switch with the canonical Router blue/green release. Roll back the
two releases together if needed. Preserve the ledger and the graph and use
receipts to reconcile ambiguous operations.
