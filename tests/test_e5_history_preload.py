from types import SimpleNamespace

import pytest

from plugmem.api import dependencies as deps


def setup_preload(monkeypatch, tmp_path, graphs):
    history_path = tmp_path / "history"
    history_path.mkdir()
    (history_path / "chroma.sqlite3").touch()
    config = SimpleNamespace(
        acu=SimpleNamespace(local_embedding_tenants=frozenset({"qtlab"})),
        e5_history_path=str(history_path),
        chroma_path=str(tmp_path / "live"),
    )
    storage = SimpleNamespace(list_graphs=lambda: graphs)
    managers = []

    class Manager:
        def __init__(self, manager_storage, llm, embedder):
            self.storage = manager_storage
            self.preloaded = []
            managers.append(self)

        def get_graph(self, graph_id):
            self.preloaded.append(graph_id)

    monkeypatch.setattr(deps, "get_config", lambda: config)
    monkeypatch.setattr(deps.chromadb, "PersistentClient", lambda **kwargs: object())
    monkeypatch.setattr(deps, "ChromaStorage", lambda **kwargs: storage)
    monkeypatch.setattr(deps, "GraphManager", Manager)
    monkeypatch.setattr(deps, "get_embedder", lambda *args, **kwargs: object())
    monkeypatch.setattr(deps, "_history_graph_managers", {})
    return managers


def test_preload_skips_tenant_without_historical_router_graph(monkeypatch, tmp_path):
    managers = setup_preload(monkeypatch, tmp_path, [])

    deps.preload_e5_history()

    assert managers == []
    assert "qtlab" not in deps._history_graph_managers


def test_preload_loads_existing_historical_router_graph(monkeypatch, tmp_path):
    managers = setup_preload(monkeypatch, tmp_path, ["router"])

    deps.preload_e5_history()

    assert len(managers) == 1
    assert managers[0].preloaded == ["router"]
    assert deps._history_graph_managers["qtlab"] is managers[0]


def test_preload_fails_when_listing_historical_graphs_fails(monkeypatch, tmp_path):
    history_path = tmp_path / "history"
    history_path.mkdir()
    (history_path / "chroma.sqlite3").touch()
    config = SimpleNamespace(
        acu=SimpleNamespace(local_embedding_tenants=frozenset({"qtlab"})),
        e5_history_path=str(history_path),
        chroma_path=str(tmp_path / "live"),
    )

    def fail_listing():
        raise PermissionError("historical Chroma access denied")

    monkeypatch.setattr(deps, "get_config", lambda: config)
    monkeypatch.setattr(deps.chromadb, "PersistentClient", lambda **kwargs: object())
    monkeypatch.setattr(deps, "ChromaStorage", lambda **kwargs: SimpleNamespace(list_graphs=fail_listing))
    monkeypatch.setattr(deps, "_history_graph_managers", {})

    with pytest.raises(PermissionError, match="historical Chroma access denied"):
        deps.preload_e5_history()
