from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple
from urllib.parse import parse_qs, urlparse, urlunparse


@dataclass(frozen=True)
class SandboxConfig:
    """
    Configuration container for the All-in-One sandbox API.

    Parameters are read from environment variables so the agent can run locally
    while still targeting remotely hosted sandboxes.
    """

    base_url: str
    faas_instance_name: str
    request_timeout: float = 60.0
    llm_model: str = os.getenv("AIO_AGENT_MODEL", "gpt-4o-mini")
    llm_base_url: str | None = os.getenv("AIO_AGENT_LLM_BASE_URL")

    @classmethod
    def from_env(cls) -> "SandboxConfig":
        """Construct config from environment variables, falling back to defaults."""
        endpoint = os.getenv("AIO_SANDBOX_ENDPOINT")
        if endpoint:
            base_url, instance_name = cls.parse_endpoint(endpoint)
        else:
            base_url = os.getenv("AIO_SANDBOX_BASE_URL")
            instance_name = os.getenv("AIO_SANDBOX_INSTANCE")
            if not base_url or not instance_name:
                raise RuntimeError(
                    "Sandbox configuration missing. Provide either AIO_SANDBOX_ENDPOINT "
                    "or both AIO_SANDBOX_BASE_URL and AIO_SANDBOX_INSTANCE."
                )
        timeout = float(os.getenv("AIO_SANDBOX_TIMEOUT", "60"))
        return cls(base_url=base_url.rstrip("/"), faas_instance_name=instance_name, request_timeout=timeout)

    @property
    def httpx_params(self) -> Dict[str, str]:
        """Query parameters that must be attached to every API call."""
        return {"faasInstanceName": self.faas_instance_name}

    @classmethod
    def parse_endpoint(cls, endpoint: str) -> Tuple[str, str]:
        """Split a full sandbox endpoint (with faasInstanceName query) into base URL + instance name."""
        parsed = urlparse(endpoint)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"Invalid sandbox endpoint: {endpoint}")
        query = parse_qs(parsed.query)
        instance = query.get("faasInstanceName", [None])[0]
        if not instance:
            raise ValueError("Sandbox endpoint must include faasInstanceName query parameter.")
        path = parsed.path.rstrip("/")
        base_url = urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))
        base_url = base_url.rstrip("/")
        if not base_url:
            base_url = f"{parsed.scheme}://{parsed.netloc}"
        return base_url, instance

    @classmethod
    def from_endpoint(cls, endpoint: str) -> "SandboxConfig":
        base_url, instance = cls.parse_endpoint(endpoint)
        timeout = float(os.getenv("AIO_SANDBOX_TIMEOUT", "60"))
        return cls(base_url=base_url, faas_instance_name=instance, request_timeout=timeout)
