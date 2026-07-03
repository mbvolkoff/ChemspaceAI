#!/usr/bin/env python
# coding: utf-8
"""
Configuration for the HIC mining pipeline.

Manages Postgres connection settings, the polite-pool contact email, and
retrieval/repair tuning knobs. Mirrors ``cs_copilot.storage.config.S3Config``:
a plain dataclass with a ``.from_env()`` classmethod evaluated at call time
(not import time) so ``load_dotenv()`` can run after this module is imported.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


class HicConfigError(ValueError):
    """Raised when required HIC pipeline configuration is missing or invalid."""


def _getenv_nonempty(*names: str) -> Optional[str]:
    """Return the first non-empty environment variable from the provided names."""
    for name in names:
        value = os.getenv(name)
        if value is None:
            continue
        normalized = value.strip()
        if normalized:
            return normalized
    return None


@dataclass
class HicConfig:
    """Configuration for the HIC mining pipeline."""

    pg_host: Optional[str]
    pg_port: str
    pg_user: Optional[str]
    pg_password: Optional[str]
    pg_database: Optional[str]
    contact_email: Optional[str]
    cache_dir: Path
    openalex_api_key: Optional[str] = None
    max_repair_attempts: int = 2
    request_timeout_seconds: float = 30.0
    rate_limit_delay_seconds: float = 0.5

    @classmethod
    def from_env(cls) -> "HicConfig":
        """
        Create HicConfig from environment variables.

        Environment Variables:
        ----------------------
        Postgres connection:
            - HIC_PG_HOST (default: localhost)
            - HIC_PG_PORT (default: 5432)
            - HIC_PG_USER
            - HIC_PG_PASSWORD
            - HIC_PG_DATABASE

        Other:
            - CONTACT_EMAIL — used as the polite-pool mailto/email param for
              OpenAlex/Unpaywall/Europe PMC. Required for real (non-dry-run) runs.
            - OPENALEX_API_KEY — optional free API key (openalex.org/settings/api)
              for higher OpenAlex rate limits during id resolution.
            - HIC_CACHE_DIR (default: data/hic_mining_cache)
            - HIC_MAX_REPAIR_ATTEMPTS (default: 2)
            - HIC_REQUEST_TIMEOUT_SECONDS (default: 30.0)
            - HIC_RATE_LIMIT_DELAY_SECONDS (default: 0.5)

        Returns:
            HicConfig: Configuration instance
        """
        pg_host = _getenv_nonempty("HIC_PG_HOST") or "localhost"
        pg_port = _getenv_nonempty("HIC_PG_PORT") or "5432"
        pg_user = _getenv_nonempty("HIC_PG_USER")
        pg_password = _getenv_nonempty("HIC_PG_PASSWORD")
        pg_database = _getenv_nonempty("HIC_PG_DATABASE")

        contact_email = _getenv_nonempty("CONTACT_EMAIL")
        openalex_api_key = _getenv_nonempty("OPENALEX_API_KEY")

        cache_dir = Path(_getenv_nonempty("HIC_CACHE_DIR") or "data/hic_mining_cache")

        max_repair_attempts = int(_getenv_nonempty("HIC_MAX_REPAIR_ATTEMPTS") or "2")
        request_timeout_seconds = float(_getenv_nonempty("HIC_REQUEST_TIMEOUT_SECONDS") or "30.0")
        rate_limit_delay_seconds = float(_getenv_nonempty("HIC_RATE_LIMIT_DELAY_SECONDS") or "0.5")

        return cls(
            pg_host=pg_host,
            pg_port=pg_port,
            pg_user=pg_user,
            pg_password=pg_password,
            pg_database=pg_database,
            contact_email=contact_email,
            cache_dir=cache_dir,
            openalex_api_key=openalex_api_key,
            max_repair_attempts=max_repair_attempts,
            request_timeout_seconds=request_timeout_seconds,
            rate_limit_delay_seconds=rate_limit_delay_seconds,
        )

    def require_postgres(self) -> None:
        """Raise HicConfigError if Postgres connection settings are incomplete."""
        missing = []
        if not self.pg_user:
            missing.append("HIC_PG_USER")
        if not self.pg_password:
            missing.append("HIC_PG_PASSWORD")
        if not self.pg_database:
            missing.append("HIC_PG_DATABASE")
        if missing:
            raise HicConfigError(
                "HIC pipeline requires Postgres configuration: " + ", ".join(missing) + "."
            )

    def require_contact_email(self) -> None:
        """Raise HicConfigError if CONTACT_EMAIL is not set (required for polite-pool APIs)."""
        if not self.contact_email:
            raise HicConfigError(
                "CONTACT_EMAIL must be set — used as the polite-pool mailto/email "
                "param for OpenAlex/Unpaywall/Europe PMC."
            )
