# Historical E5 recall

PlugMem can load a separate Chroma database of locally recomputed historical
vectors. Set `PLUGMEM_E5_HISTORY_PATH` to the migration's verified Chroma
directory. Keep `CHROMA_PATH` and the operation ledger at their live locations.
Each account's historical and live graphs retain their original node IDs and
links within their respective database. New memories and recall audit entries
continue writing to the live E5 namespace.

Use the existing authenticated internal Router retrieve endpoint with the
account's usual credentials and `include_history: true` for a local historical
lookup. The top-level `history` object reports matches from the account's legacy
graph, and `variables` and `reasoning_prompt` retain their live-only results.
Standard Router retrieval leaves the option unset. This keeps historical text
out of upstream model prompts. The lookup reuses the live E5 query vectors
within the same operation and uses the same receipt and account isolation.

Remove `PLUGMEM_E5_HISTORY_PATH` and gracefully restart PlugMem to withdraw the
historical lookup. Retain the archive, source backup, live Chroma directory, and
live operation ledger when rolling back.
