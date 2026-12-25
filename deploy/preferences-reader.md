# ACU preferences reader

The Console provides a signed-in user view over the existing Chroma graph. The adapter reads only the graph's semantic, procedural and episodic metadata segments with SQLite `mode=ro` and `query_only`. Tags, subgoals and recorded episode links appear with the corresponding entries. Confirm schema compatibility against a read-only snapshot when upgrading Chroma.

The adapter accepts only Unix socket connections. Install `plugmem/preferences_reader.py` at `/usr/local/lib/plugmem/preferences_reader.py` and the provided systemd unit in the system unit directory. The Console's existing read-only catalog mount carries the socket. Keep `.acu-preferences` excluded from Git and build contexts, mode `0700` and owned by root. Keep `/etc/plugmem/preferences-accounts.json` mode `0600`, owned by root, and outside source control. It maps string Console account IDs to verified PlugMem tenant names. Accounts without verified mappings cannot browse tenant data. Keep the socket restricted to trusted Console processes.

For an account using the local E5 graph, prefix its verified tenant with `e5u8-761b726d-` in this reader map. Each tenant can belong to only one account across the standard and local namespaces.

Verify both existing PlugMem service health and reader access through an authenticated Console request. Check at least one bound account, an unbound account, and an unauthenticated request. Reader rollback consists of disabling and stopping `plugmem-preferences-reader.service`. The original PlugMem process and Chroma data have independent lifecycles.
