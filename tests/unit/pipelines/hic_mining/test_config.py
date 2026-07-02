#!/usr/bin/env python
# coding: utf-8
"""
Tests for HicConfig.from_env() and its validation helpers.
"""

import pytest

from cs_copilot.pipelines.hic_mining.config import HicConfig, HicConfigError


class TestHicConfigFromEnv:
    def test_defaults_when_unset(self, monkeypatch):
        for var in [
            "HIC_PG_HOST",
            "HIC_PG_PORT",
            "HIC_PG_USER",
            "HIC_PG_PASSWORD",
            "HIC_PG_DATABASE",
            "CONTACT_EMAIL",
            "HIC_CACHE_DIR",
            "OPENALEX_API_KEY",
        ]:
            monkeypatch.delenv(var, raising=False)
        config = HicConfig.from_env()
        assert config.pg_host == "localhost"
        assert config.pg_port == "5432"
        assert config.contact_email is None
        assert config.openalex_api_key is None
        assert config.max_repair_attempts == 2

    def test_reads_openalex_api_key(self, monkeypatch):
        monkeypatch.setenv("OPENALEX_API_KEY", "test-key-123")
        config = HicConfig.from_env()
        assert config.openalex_api_key == "test-key-123"

    def test_reads_overrides(self, monkeypatch):
        monkeypatch.setenv("HIC_PG_HOST", "db.example.com")
        monkeypatch.setenv("HIC_PG_USER", "hic")
        monkeypatch.setenv("HIC_PG_PASSWORD", "secret")
        monkeypatch.setenv("HIC_PG_DATABASE", "hic_mining")
        monkeypatch.setenv("CONTACT_EMAIL", "test@example.com")
        monkeypatch.setenv("HIC_MAX_REPAIR_ATTEMPTS", "3")

        config = HicConfig.from_env()
        assert config.pg_host == "db.example.com"
        assert config.pg_user == "hic"
        assert config.contact_email == "test@example.com"
        assert config.max_repair_attempts == 3


class TestRequirePostgres:
    def test_raises_when_incomplete(self, monkeypatch):
        for var in ["HIC_PG_USER", "HIC_PG_PASSWORD", "HIC_PG_DATABASE"]:
            monkeypatch.delenv(var, raising=False)
        config = HicConfig.from_env()
        with pytest.raises(HicConfigError):
            config.require_postgres()

    def test_passes_when_complete(self, monkeypatch):
        monkeypatch.setenv("HIC_PG_USER", "hic")
        monkeypatch.setenv("HIC_PG_PASSWORD", "secret")
        monkeypatch.setenv("HIC_PG_DATABASE", "hic_mining")
        config = HicConfig.from_env()
        config.require_postgres()  # should not raise


class TestRequireContactEmail:
    def test_raises_when_missing(self, monkeypatch):
        monkeypatch.delenv("CONTACT_EMAIL", raising=False)
        config = HicConfig.from_env()
        with pytest.raises(HicConfigError):
            config.require_contact_email()
