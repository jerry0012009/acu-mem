"""FastAPI dependency injection — wires up config, clients, and GraphManager."""
from __future__ import annotations

import logging
import os
import threading
from functools import lru_cache
from pathlib import Path

import chromadb

from plugmem.clients.acu import ACUEmbeddingClient, ACULLMClient, ACURelay, require_acu_request
from plugmem.clients.acu_state import ACULedger
from plugmem.clients.embedding import (
    EmbeddingClient,
    HTTPEmbeddingClient,
    LocalDeterministicEmbeddingClient,
    PlugMemEmbeddingFunction,
)
from plugmem.clients.llm import LLMClient, OpenAICompatibleLLMClient
from plugmem.clients.llm_router import LLMRouter
from plugmem.config import ACUConfig, LOCAL_EMBEDDING_MODEL, PlugMemConfig
from plugmem.graph_manager import GraphManager
from plugmem.storage.chroma import ChromaStorage

logger = logging.getLogger(__name__)
api_lock = threading.Lock()
_manager_lock = threading.Lock()


@lru_cache
def get_config() -> PlugMemConfig:
    """Build config from environment variables."""
    mode = os.getenv("PLUGMEM_INFERENCE_MODE", "legacy")
    if mode not in {"legacy", "acu"}:
        raise ValueError("PLUGMEM_INFERENCE_MODE must be legacy or acu")
    acu = None
    if mode == "acu":
        acu = ACUConfig.parse(
            os.getenv("ACU_NEW_API_BASE_URL", ""),
            os.getenv("ACU_LLM_MODEL", ""),
            os.getenv("ACU_EMBEDDING_MODEL", ""),
            os.getenv("PLUGMEM_ACU_TENANT_KEYS", ""),
            os.getenv("ACU_MEM_SERVICE_KEY", ""),
            os.getenv("PLUGMEM_ACU_STATE_PATH", ""),
            os.getenv("PLUGMEM_ROUTER_KEY", ""),
            Path(accounts).read_text() if (accounts := os.getenv("PLUGMEM_ROUTER_ACCOUNTS_FILE")) else "{}",
            os.getenv("PLUGMEM_LOCAL_EMBEDDING_TENANTS", ""),
        )
    return PlugMemConfig(
        llm_base_url=os.getenv("LLM_BASE_URL", ""),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", ""),
        embedding_base_url=os.getenv("EMBEDDING_BASE_URL", ""),
        embedding_model=os.getenv("EMBEDDING_MODEL", "nvidia/NV-Embed-v2"),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", ""),
        chroma_mode=os.getenv("CHROMA_MODE", "persistent"),
        chroma_path=os.getenv("CHROMA_PATH", "./data/chroma"),
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        api_key=os.getenv("PLUGMEM_API_KEY"),
        max_retries=int(os.getenv("LLM_MAX_RETRIES", "5")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        llm_top_p=float(os.getenv("LLM_TOP_P", "1.0")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
        embedding_max_text_len=int(os.getenv("EMBEDDING_MAX_TEXT_LEN", "8192")),
        acu=acu,
        e5_history_path=os.getenv("PLUGMEM_E5_HISTORY_PATH", ""),
    )


_llm_client: LLMClient | LLMRouter | None = None
_embedding_client: EmbeddingClient | None = None
_graph_manager: GraphManager | None = None
_acu_graph_managers: dict[tuple[str, bool], GraphManager] = {}
_history_graph_managers: dict[str, GraphManager] = {}


class ArchiveLLM(LLMClient):
    def complete(self, messages, temperature=0, top_p=1.0, max_tokens=4096):
        raise RuntimeError("Historical memory cannot be sent to a language model")


@lru_cache
def get_acu_ledger(path: str) -> ACULedger:
    return ACULedger(path)


def get_llm(config: PlugMemConfig | None = None) -> LLMClient | LLMRouter:
    """Return the LLM client(s).

    If ``LLM_CONFIG_PATH`` points to a YAML file, an :class:`LLMRouter` with
    per-role clients is returned.  Otherwise a single
    :class:`OpenAICompatibleLLMClient` built from env vars is returned.
    """
    global _llm_client
    cfg = config or get_config()
    if cfg.acu:
        return ACULLMClient(ACURelay(cfg.acu), cfg.acu.llm_model)
    if _llm_client is None:
        llm_config_path = os.getenv("LLM_CONFIG_PATH", "")
        if llm_config_path and Path(llm_config_path).is_file():
            _llm_client = LLMRouter.from_yaml(llm_config_path)
            logger.info("LLM routing loaded from %s", llm_config_path)
        else:
            _llm_client = OpenAICompatibleLLMClient(
                base_url=cfg.llm_base_url,
                api_key=cfg.llm_api_key,
                model=cfg.llm_model,
                max_retries=cfg.max_retries,
            )
    return _llm_client


_OPENAI_EMBED_URL = "https://api.openai.com/v1/embeddings"
_OPENAI_DEFAULT_MODEL = "text-embedding-3-small"


def get_embedder(config: PlugMemConfig | None = None, *, local_embedding: bool = False) -> EmbeddingClient:
    """Resolve the embedder via a three-tier cascade.

    1. ``EMBEDDING_BASE_URL`` set → ``HTTPEmbeddingClient`` against that URL,
       optionally authed with ``EMBEDDING_API_KEY``. The canonical path for
       self-hosted NV-Embed-v2 or any custom provider.
    2. ``OPENAI_API_KEY`` set → OpenAI ``text-embedding-3-small`` (override
       the model with ``EMBEDDING_MODEL``). Convenient no-GPU fallback.
    3. Otherwise → ``LocalDeterministicEmbeddingClient`` (sha256-based, demo
       only — not semantically meaningful).
    """
    global _embedding_client
    cfg = config or get_config()
    if cfg.acu:
        model = LOCAL_EMBEDDING_MODEL if local_embedding else cfg.acu.embedding_model
        return ACUEmbeddingClient(ACURelay(cfg.acu), model, cfg.embedding_max_text_len)
    if _embedding_client is not None:
        return _embedding_client

    openai_key = os.getenv("OPENAI_API_KEY", "")

    if cfg.embedding_model == "nvidia/NV-Embed-v2" and not cfg.embedding_base_url:
        raise ValueError(
            "Server is configured to use 'nvidia/NV-Embed-v2' but EMBEDDING_BASE_URL is not set. "
            "Please set EMBEDDING_BASE_URL to point to your NV-Embed-v2 embedding server to prevent silent degradation or dimension mismatches."
        )

    if cfg.embedding_base_url:
        _embedding_client = HTTPEmbeddingClient(
            base_url=cfg.embedding_base_url,
            model=cfg.embedding_model,
            api_key=cfg.embedding_api_key or None,
            max_text_len=cfg.embedding_max_text_len,
        )
        logger.info(
            "Embedder: HTTP %s (model=%s, auth=%s)",
            cfg.embedding_base_url, cfg.embedding_model,
            "yes" if cfg.embedding_api_key else "no",
        )
        return _embedding_client

    if openai_key:
        # User didn't pin a base URL but has an OpenAI key — use it.
        # EMBEDDING_MODEL still wins so they can pick -3-large or similar.
        model = cfg.embedding_model
        if model == "nvidia/NV-Embed-v2":
            # Default config value — assume they want OpenAI's default since
            # they didn't override either field.
            model = _OPENAI_DEFAULT_MODEL
        _embedding_client = HTTPEmbeddingClient(
            base_url=_OPENAI_EMBED_URL,
            model=model,
            api_key=openai_key,
            max_text_len=cfg.embedding_max_text_len,
        )
        logger.info(
            "Embedder: OpenAI fallback %s (paid via OPENAI_API_KEY). "
            "Set EMBEDDING_BASE_URL to override or unset OPENAI_API_KEY "
            "to fall through to the local deterministic embedder.",
            model,
        )
        return _embedding_client

    logger.warning(
        "Embedder: LocalDeterministicEmbeddingClient (sha256). "
        "Suitable for the demo and tests, NOT for retrieval quality. "
        "Set EMBEDDING_BASE_URL or OPENAI_API_KEY to enable a real embedder."
    )
    _embedding_client = LocalDeterministicEmbeddingClient()
    return _embedding_client


def get_chroma_client(config: PlugMemConfig):
    if config.chroma_mode == "http":
        return chromadb.HttpClient(host=config.chroma_host, port=config.chroma_port)
    if config.chroma_mode == "ephemeral":
        return chromadb.EphemeralClient()
    return chromadb.PersistentClient(path=config.chroma_path)


def _build_graph_manager(config: PlugMemConfig, collection_prefix: str = "", *, local_embedding: bool = False) -> GraphManager:
    embedder = get_embedder(config, local_embedding=local_embedding)
    storage = ChromaStorage(
        client=get_chroma_client(config),
        embedding_function=PlugMemEmbeddingFunction(embedder),
        collection_prefix=collection_prefix,
    )
    return GraphManager(storage=storage, llm=get_llm(config), embedder=embedder)


def get_graph_manager(config: PlugMemConfig | None = None) -> GraphManager:
    global _graph_manager
    cfg = config or get_config()
    if cfg.acu:
        request = require_acu_request()
        tenant = request.tenant
        local_embedding = tenant in cfg.acu.local_embedding_tenants
        scope = (tenant, local_embedding)
        with _manager_lock:
            if scope not in _acu_graph_managers:
                prefix = f"acu-e5u8-761b726d-{tenant}_" if local_embedding else f"acu-{tenant}_"
                _acu_graph_managers[scope] = _build_graph_manager(cfg, collection_prefix=prefix, local_embedding=local_embedding)
            return _acu_graph_managers[scope]
    if _graph_manager is None:
        _graph_manager = _build_graph_manager(cfg)
    return _graph_manager


def preload_e5_history() -> None:
    config = get_config()
    if not config.acu or not config.e5_history_path:
        return
    path = Path(config.e5_history_path)
    if not (path / "chroma.sqlite3").is_file():
        raise RuntimeError("Historical E5 database unavailable")
    if path.resolve() == Path(config.chroma_path).resolve():
        raise RuntimeError("Historical E5 database must be separate from live Chroma")
    client = chromadb.PersistentClient(path=str(path), settings=chromadb.Settings(anonymized_telemetry=False))
    for tenant in sorted(config.acu.local_embedding_tenants):
        storage = ChromaStorage(client=client, collection_prefix=f"acu-{tenant}_")
        if "router" not in storage.list_graphs():
            continue
        manager = GraphManager(storage, ArchiveLLM(), get_embedder(config, local_embedding=True))
        manager.get_graph("router")
        _history_graph_managers[tenant] = manager


def get_e5_history_graph():
    request = require_acu_request(for_inference=True)
    if request.router_lifecycle and request.embedding_role == "query":
        manager = _history_graph_managers.get(request.tenant)
        if manager is not None:
            return manager.get_graph("router")
    return None


def reset_singletons() -> None:
    """Reset cached singletons — useful for testing."""
    global _llm_client, _embedding_client, _graph_manager
    _llm_client = None
    _embedding_client = None
    _graph_manager = None
    _acu_graph_managers.clear()
    _history_graph_managers.clear()
    get_config.cache_clear()
