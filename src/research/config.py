"""Service settings, read once from the environment.

Secret values are moved out of ``os.environ`` when they are read, so no child process
started later by the service can inherit them. They live only on the objects that use them.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, SecretStr

SECRET_ENV_VARS: tuple[str, ...] = (
    "TURBOPUFFER_API_KEY",
    "RESEARCH_API_TOKEN",
    "RESEARCH_REVIEWER_TOKEN",
    "EMBEDDER_TOKEN",
    "RESEARCH_DEVELOPER_TOKEN",
    "ANTHROPIC_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_PROXY_TOKEN_ID",
    "MODAL_PROXY_TOKEN_SECRET",
    "LEANSTRAL_URL",
    "OPENALEX_API_KEY",
    "S2_API_KEY",
    "CORE_API_KEY",
    "CHAT_DB_URL",
    "SPACES_KEY_ID",
    "SPACES_SECRET_KEY",
)


def parse_model_urls(value: str) -> dict[str, str]:
    """``model=url,model=url`` (``MODAL_MODEL_API_URLS``): each Modal Model API has its own service URL."""
    out: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in value.split(","))):
        model, sep, url = item.partition("=")
        if not sep or not model.strip() or not url.strip().startswith("https://"):
            raise ValueError(f"MODAL_MODEL_API_URLS entry must be model=https://...: {item!r}")
        out[model.strip()] = url.strip()
    return out


def _take(name: str, *, pop: bool) -> str | None:
    value = os.environ.pop(name, None) if pop else os.environ.get(name)
    return value or None


class Settings(BaseModel):
    turbopuffer_api_key: SecretStr | None = None
    turbopuffer_region: str = "gcp-us-central1"
    namespace_prefix: str = ""
    api_token: SecretStr | None = None
    reviewer_token: SecretStr | None = None
    developer_token: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    modal_token_id: SecretStr | None = None  # account token (`modal token new`): deploys only, not needed here
    modal_token_secret: SecretStr | None = None
    # Modal Proxy Token (wk-/ws-): the only credential Model APIs accept, also used for Leanstral.
    modal_proxy_token_id: SecretStr | None = None
    modal_proxy_token_secret: SecretStr | None = None
    modal_model_api_urls: dict[str, str] = {}  # model id -> that Model API's service URL
    leanstral_url: SecretStr | None = None  # the deployed Leanstral batch endpoint, when there is one
    openalex_api_key: SecretStr | None = None
    s2_api_key: SecretStr | None = None
    core_api_key: SecretStr | None = None
    discovery_contact_email: str | None = None
    bind_host: str = "127.0.0.1"
    port: int = 8710
    embedder_url: str | None = None
    embedder_token: SecretStr | None = None
    state_dir: Path = Path("state")
    repo_dir: Path = Path(".")
    chat_db_url: SecretStr | None = None
    chat_memory_index: bool = False
    audit_socket: Path | None = None  # the audit writer's Unix socket; unset = conversations are not audited
    raw_store: str = "local"  # local (state/raw) or s3 (the private Spaces bucket)
    spaces_region: str = "nyc3"
    spaces_endpoint: str | None = None
    spaces_bucket: str | None = None
    spaces_key_id: SecretStr | None = None
    spaces_secret_key: SecretStr | None = None
    embedder_bulk_url: str | None = None  # GPU endpoint for bulk document embedding; falls back to EMBEDDER_URL
    citations_online: bool = False  # resolve DOIs and arXiv ids over the network (tests stay offline)

    @classmethod
    def from_env(cls, *, pop_secrets: bool = True) -> Settings:
        """Build settings from env vars. With ``pop_secrets`` the secret vars are removed."""
        def secret(name: str) -> SecretStr | None:
            value = _take(name, pop=pop_secrets)
            return SecretStr(value) if value else None

        return cls(
            turbopuffer_api_key=secret("TURBOPUFFER_API_KEY"),
            turbopuffer_region=os.environ.get("TURBOPUFFER_REGION", "gcp-us-central1"),
            namespace_prefix=os.environ.get("TPUF_NAMESPACE_PREFIX", ""),
            api_token=secret("RESEARCH_API_TOKEN"),
            reviewer_token=secret("RESEARCH_REVIEWER_TOKEN"),
            developer_token=secret("RESEARCH_DEVELOPER_TOKEN"),
            anthropic_api_key=secret("ANTHROPIC_API_KEY"),
            modal_token_id=secret("MODAL_TOKEN_ID"),
            modal_token_secret=secret("MODAL_TOKEN_SECRET"),
            modal_proxy_token_id=secret("MODAL_PROXY_TOKEN_ID"),
            modal_proxy_token_secret=secret("MODAL_PROXY_TOKEN_SECRET"),
            modal_model_api_urls=parse_model_urls(os.environ.get("MODAL_MODEL_API_URLS", "")),
            leanstral_url=secret("LEANSTRAL_URL"),
            openalex_api_key=secret("OPENALEX_API_KEY"),
            s2_api_key=secret("S2_API_KEY"),
            core_api_key=secret("CORE_API_KEY"),
            discovery_contact_email=os.environ.get("DISCOVERY_CONTACT_EMAIL") or None,
            bind_host=os.environ.get("RESEARCH_BIND_HOST", "127.0.0.1"),
            port=int(os.environ.get("RESEARCH_PORT", "8710")),
            embedder_url=os.environ.get("EMBEDDER_URL") or None,
            embedder_token=secret("EMBEDDER_TOKEN"),
            state_dir=Path(os.environ.get("RESEARCH_STATE_DIR", "state")),
            repo_dir=Path(os.environ.get("RESEARCH_REPO_DIR", ".")),
            chat_db_url=secret("CHAT_DB_URL"),
            chat_memory_index=os.environ.get("CHAT_MEMORY_INDEX", "").lower() in ("1", "true", "yes"),
            audit_socket=Path(os.environ["AUDIT_SOCKET"]) if os.environ.get("AUDIT_SOCKET") else None,
            raw_store=os.environ.get("RAW_STORE", "local"),
            spaces_region=os.environ.get("SPACES_REGION", "nyc3"),
            spaces_endpoint=os.environ.get("SPACES_ENDPOINT") or None,
            spaces_bucket=os.environ.get("SPACES_BUCKET") or None,
            spaces_key_id=secret("SPACES_KEY_ID"),
            spaces_secret_key=secret("SPACES_SECRET_KEY"),
            embedder_bulk_url=os.environ.get("EMBEDDER_BULK_URL") or None,
            citations_online=(os.environ.get("RESEARCH_CITATIONS_ONLINE") or "1").lower() in ("1", "true", "yes"),
        )

    def provider_keys(self) -> dict[str, str | None]:
        def val(s: SecretStr | None) -> str | None:
            return s.get_secret_value() if s else None

        proxy = None
        if self.modal_proxy_token_id and self.modal_proxy_token_secret:
            proxy = f"{val(self.modal_proxy_token_id)}.{val(self.modal_proxy_token_secret)}"
        return {"anthropic": val(self.anthropic_api_key), "modal": proxy}

    def discovery_keys(self) -> dict[str, str | None]:
        def val(s: SecretStr | None) -> str | None:
            return s.get_secret_value() if s else None

        return {
            "contact_email": self.discovery_contact_email,
            "openalex_api_key": val(self.openalex_api_key),
            "s2_api_key": val(self.s2_api_key),
            "core_api_key": val(self.core_api_key),
        }

    def secret_values(self) -> list[str]:
        """Every secret this process holds, for log redaction."""
        out: list[str] = []
        for value in self.__dict__.values():
            if isinstance(value, SecretStr):
                out.append(value.get_secret_value())
        return [v for v in out if v]
