# Historical E5 recall

PlugMem can load a separate Chroma database of locally recomputed historical
vectors. Set `PLUGMEM_E5_HISTORY_PATH` to the migration's verified Chroma
directory. Keep `CHROMA_PATH` and the operation ledger at their live locations.
Each account's historical and live graphs retain their original node IDs and
links within their respective database. New memories and recall audit entries
continue writing to the live E5 namespace.

The existing authenticated Router retrieval endpoint uses both graphs for the
account's default recall. Each graph evaluates the filters and follows links
inside its own namespace. PlugMem then orders the selected semantic and
procedural candidates by their existing scores, deduplicates identical text,
and applies the Router's 1,000-character limit before returning the usual
fields. It reuses the same E5 query vectors and caller receipt across both
graphs. Recall audits record live and historical selected IDs separately.

Remove `PLUGMEM_E5_HISTORY_PATH` and gracefully restart PlugMem to withdraw the
historical lookup. Retain the archive, source backup, live Chroma directory, and
live operation ledger when rolling back.
