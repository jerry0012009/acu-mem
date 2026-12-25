from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlsplit

LOCAL_EMBEDDING_MODEL = "local/multilingual-e5-small-u8-761b726d"
ROUTER_E5_PREFIX = "private-"


@dataclass(frozen=True)
class ACUConfig:
    base_url: str
    llm_model: str
    embedding_model: str
    tenant_keys: dict[str, str] = field(repr=False)
    service_key: str = field(repr=False)
    state_path: str
    router_key: str = field(default="", repr=False)
    router_accounts: dict[str, str] = field(default_factory=dict)
    local_embedding_tenants: frozenset[str] = frozenset()

    def router_tenant(self, user: str, enrollment: list[bytes]) -> str | None:
        tenant = self.router_accounts.get(user)
        if not enrollment:
            return tenant
        if enrollment != [b"local-e5-v1"]:
            return None
        if tenant is not None:
            return tenant if tenant in self.local_embedding_tenants else None
        return ROUTER_E5_PREFIX + user

    def uses_local_embedding(self, tenant: str) -> bool:
        return tenant.startswith(ROUTER_E5_PREFIX) or tenant in self.local_embedding_tenants

    @classmethod
    def parse(
        cls, base_url: str, llm_model: str, embedding_model: str, tenant_keys: str,
        service_key: str, state_path: str, router_key: str = "", router_accounts: str = "{}",
        local_embedding_tenants: str = "",
    ) -> ACUConfig:
        try:
            url = urlsplit(base_url)
            valid_url = (
                url.hostname and url.port != 0
                and not (url.username or url.password or "@" in url.netloc or url.query or url.fragment)
                and not re.search(r"[\s,\\?#]", base_url)
                and url.path.rstrip("/") == "/internal/services/acu-mem/v1"
                and (url.scheme == "https" or (
                    url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
                ))
            )
        except ValueError:
            valid_url = False
        if not valid_url:
            raise ValueError("ACU_NEW_API_BASE_URL must use the private acu-mem ingress over HTTPS or loopback HTTP")
        if not all(
            re.fullmatch(r"[A-Za-z0-9._:/-]+", model) and model.lower() not in {"acu-auto", "acu-high"}
            for model in (llm_model, embedding_model)
        ):
            raise ValueError("ACU_LLM_MODEL and ACU_EMBEDDING_MODEL must specify fixed models")
        try:
            keys = json.loads(tenant_keys)
        except ValueError:
            keys = None
        if not isinstance(keys, dict) or not keys or any(
            not re.fullmatch(r"[a-z0-9]{1,24}", tenant)
            or not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,}", key)
            for tenant, key in keys.items()
        ) or len(set(keys.values())) != len(keys):
            raise ValueError("PLUGMEM_ACU_TENANT_KEYS must map tenant names to distinct service keys")
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,}", service_key) or service_key in keys.values():
            raise ValueError("ACU_MEM_SERVICE_KEY must be a distinct private ingress credential")
        if not state_path.startswith("/"):
            raise ValueError("PLUGMEM_ACU_STATE_PATH must be an absolute persistent operation ledger path")
        accounts = json.loads(router_accounts)
        if not isinstance(accounts, dict) or any(
            not re.fullmatch(r"[1-9][0-9]{0,17}", user)
            or not isinstance(tenant, str) or tenant not in keys
            for user, tenant in accounts.items()
        ) or len(set(accounts.values())) != len(accounts):
            raise ValueError("Expected a one-to-one ACU account to tenant mapping")
        if (router_key or accounts) and (
            not re.fullmatch(r"[A-Za-z0-9_-]{32,}", router_key)
            or router_key in keys.values() or router_key == service_key or not accounts
        ):
            raise ValueError("Router lifecycle requires a distinct key and verified account mappings")
        local_tenants = frozenset(local_embedding_tenants.split(",")) if local_embedding_tenants else frozenset()
        if embedding_model == LOCAL_EMBEDDING_MODEL or not local_tenants.issubset(accounts.values()):
            raise ValueError("Local embedding requires an explicit list of mapped Router tenants")
        return cls(base_url.rstrip("/"), llm_model, embedding_model, keys, service_key, state_path,
                   router_key, accounts, local_tenants)


@dataclass
class PlugMemConfig:
    """Central configuration for the PlugMem service."""

    # LLM
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""

    # Embeddings
    embedding_base_url: str = ""
    embedding_model: str = "nvidia/NV-Embed-v2"
    embedding_api_key: str = ""  # for auth-gated OpenAI-compatible endpoints

    # ChromaDB
    chroma_mode: str = "persistent"  # "persistent" | "http" | "ephemeral"
    chroma_path: str = "./data/chroma"  # for persistent mode
    chroma_host: str = "localhost"  # for http mode
    chroma_port: int = 8000  # for http mode

    # Service
    api_key: Optional[str] = None  # for service auth

    # LLM call defaults
    max_retries: int = 5
    llm_temperature: float = 0.0
    llm_top_p: float = 1.0
    llm_max_tokens: int = 4096

    # Embedding limits
    embedding_max_text_len: int = 8192

    acu: ACUConfig | None = None
    e5_history_path: str = ""
